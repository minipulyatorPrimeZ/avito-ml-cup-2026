"""fedos: out-of-fold fine-tune of a member on val, without the trajectory encoder (Colab).

``scripts/07_finetune.py`` of the package with one change: the fine-tune
branch reads the 31 extras that need no trajectory encoder (the 42 of
``FINETUNE_EXTRAS`` minus the 11 ``pre_*``). Folds, seeds, optimiser,
schedule and averaging are those of the recipe (``configs/recipes/finetune.toml``
values; only ``file_tag`` differs).

Writes ``predictions/nn_<member>_<tag>_val_oof.npy`` and ``..._test.npy``
under ``--out-dir``, copies them and the log to ``--drive-dir`` and writes
``ft_done_<tag>.json`` there (val NDCG before/after, sha256). A finished
fine-tune is not repeated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import numpy as np

from avito_ranker.data.flatten import read_feeds, rows_of_feeds
from avito_ranker.data.loader import ExtrasScaling, SplitTensors, load_split
from avito_ranker.features.names import FINETUNE_EXTRAS
from avito_ranker.features.store import load_input
from avito_ranker.metrics import ndcg
from avito_ranker.model import build_ranker, read_checkpoint
from avito_ranker.training import finetune as finetune_mod
from avito_ranker.training.finetune import (
    FinetuneRecipe,
    FinetuneResult,
    FoldReport,
    feed_ndcg,
    finetune,
    load_finetune_recipe,
    load_finetune_splits,
)
from avito_ranker.training.predict import predict, save_scores, tf32_matmul

_BASE_NO_ENCODER_MIN = 31
_EXPECTED_ENCODER_EXTRAS = 11
EXTRAS_NO_ENCODER = tuple(name for name in FINETUNE_EXTRAS if not name.startswith("pre_"))
assert (
    len(EXTRAS_NO_ENCODER) >= _BASE_NO_ENCODER_MIN
    and len(FINETUNE_EXTRAS) - len(EXTRAS_NO_ENCODER) == _EXPECTED_ENCODER_EXTRAS
), (len(FINETUNE_EXTRAS), len(EXTRAS_NO_ENCODER))


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def default_eval_feeds_path() -> Path:
    """Locate eval_feeds_10791.txt from g153_colab_worker (in sparse-checkout) or g152_hvz_modal."""
    own = Path(__file__).resolve().parent / "eval_feeds_10791.txt"   # конвейер B: файл лежит рядом со скриптом
    if own.is_file():
        return own
    fedos_pkg = Path(__file__).resolve().parents[2]
    for rel in ("g153_colab_worker/worker/hvz/eval_feeds_10791.txt", "g152_hvz_modal/eval_feeds_10791.txt"):
        cand = fedos_pkg / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"eval_feeds_10791.txt not found under {fedos_pkg}; pass --eval-feeds")


def compute_outer_exclude_partition(eval_feeds_path: Path) -> dict:
    """Split val feeds into train_pool and excluded (eval_feeds union {user_id > 0 in eval_feeds})."""
    raw_tokens = eval_feeds_path.read_text(encoding="utf-8").split()
    if not raw_tokens:
        raise ValueError(f"empty eval feeds file: {eval_feeds_path}")
    raw_eval = np.array([int(x) for x in raw_tokens], dtype=np.int64)
    eval_ids = np.unique(raw_eval)
    if len(eval_ids) != len(raw_eval):
        raise ValueError(f"duplicate feed_id entries in {eval_feeds_path}")

    feeds = read_feeds("val")
    val_feed_ids = feeds["feed_id"].to_numpy().astype(np.int64)
    val_user_ids = feeds["user_id"].to_numpy().astype(np.int64)
    val_sizes = feeds["M"].to_numpy().astype(np.int64)
    val_offsets = feeds["cand_off"].to_numpy().astype(np.int64)

    eval_feed_mask = np.isin(val_feed_ids, eval_ids)
    if int(eval_feed_mask.sum()) != len(eval_ids):
        raise ValueError(f"{eval_feeds_path}: matched {int(eval_feed_mask.sum())} of {len(eval_ids)} feeds in val")

    eval_users = np.unique(val_user_ids[eval_feed_mask])
    eval_users = eval_users[eval_users > 0]
    excluded_user_mask = (val_user_ids > 0) & np.isin(val_user_ids, eval_users)
    excluded_feed_mask = eval_feed_mask | excluded_user_mask

    train_pool_feeds = np.flatnonzero(~excluded_feed_mask)
    excluded_feeds = np.flatnonzero(excluded_feed_mask)
    eval_feeds_idx = np.flatnonzero(eval_feed_mask)
    if len(train_pool_feeds) == 0 or len(excluded_feeds) == 0:
        raise ValueError(
            f"outer-eval-exclude leaves invalid partition: train_pool={len(train_pool_feeds)}, "
            f"excluded={len(excluded_feeds)}"
        )
    fit_rows = rows_of_feeds(val_offsets[train_pool_feeds], val_sizes[train_pool_feeds])
    return {
        "eval_ids": eval_ids,
        "eval_users": eval_users,
        "eval_feeds_idx": eval_feeds_idx,
        "excluded_feeds": excluded_feeds,
        "train_pool_feeds": train_pool_feeds,
        "fit_rows": fit_rows,
        "eval_feeds_count": int(len(eval_feeds_idx)),
        "excluded_users_count": int(len(eval_users)),
        "excluded_feeds_count": int(len(excluded_feeds)),
        "train_pool_feeds_count": int(len(train_pool_feeds)),
        "train_pool_candidates_count": int(len(fit_rows)),
    }


def load_outer_finetune_splits(view, device: str | torch.device, extras: tuple[str, ...],
                               eval_feeds_path: Path) -> tuple[SplitTensors, SplitTensors, dict, ExtrasScaling]:
    """Load val and test while fitting extras normalisation strictly on non-excluded val rows."""
    partition = compute_outer_exclude_partition(eval_feeds_path)
    val = load_split("val", view, device)
    fit_rows = partition["fit_rows"]
    raw_cols = [load_input("val", name, mmap=False).astype(np.float32) for name in extras]
    values = np.stack(raw_cols, 1)
    fit_values = values[fit_rows].copy()
    log_columns = (np.nanmin(fit_values, 0) >= 0) & (np.nanmax(fit_values, 0) > 20)
    fit_values[:, log_columns] = np.log1p(np.maximum(fit_values[:, log_columns], 0))
    scaling = ExtrasScaling(log_columns, np.nanmean(fit_values, 0), np.nanstd(fit_values, 0) + 1e-6)
    del fit_values, raw_cols
    values[:, scaling.log_columns] = np.log1p(np.maximum(values[:, scaling.log_columns], 0))
    values = np.clip((values - scaling.mean) / scaling.std, -6, 6)
    values = np.nan_to_num(values, nan=0.0)
    val.finetune_extras = torch.from_numpy(values.astype(np.float32)).to(val.device)
    del values
    test = load_split("test", view, device)
    test.attach_finetune_extras(extras, scaling)
    return val, test, partition, scaling


def finetune_outer_excluded(checkpoint, val: SplitTensors, test: SplitTensors, recipe: FinetuneRecipe,
                            partition: dict, log) -> tuple[FinetuneResult, dict]:
    """5-fold GroupKFold FT strictly on train_pool_feeds; OOF on train_pool, 5-fold mean on excluded/EVAL and test."""
    if checkpoint.config.n_finetune_extras:
        raise ValueError("the checkpoint has a fine-tune branch already; start from a member as it left training")
    if val.finetune_extras is None or test.finetune_extras is None:
        raise ValueError("val and test need the fine-tune extras")

    train_pool_feeds = partition["train_pool_feeds"]
    excluded_feeds = partition["excluded_feeds"]
    eval_feeds_idx = partition["eval_feeds_idx"]
    eval_users = partition["eval_users"]

    pool_user_ids = val.user_ids[train_pool_feeds]
    local_folds = finetune_mod.user_folds(pool_user_ids, recipe.n_folds)
    finetune_mod.check_folds(pool_user_ids, local_folds)
    folds = [(train_pool_feeds[tr], train_pool_feeds[ho]) for tr, ho in local_folds]

    excluded_set = set(excluded_feeds.tolist())
    eval_user_set = set(eval_users.tolist())
    for k, (tr, ho) in enumerate(folds):
        if excluded_set.intersection(tr.tolist()) or excluded_set.intersection(ho.tolist()):
            raise ValueError(f"fold {k}: excluded EVAL feeds/users leaked into fold")
        tr_users = set(val.user_ids[tr][val.user_ids[tr] > 0].tolist())
        ho_users = set(val.user_ids[ho][val.user_ids[ho] > 0].tolist())
        if eval_user_set.intersection(tr_users) or eval_user_set.intersection(ho_users):
            raise ValueError(f"fold {k}: EVAL user_id > 0 leaked into fold")
        if tr_users.intersection(ho_users):
            raise ValueError(f"fold {k}: logged-in user appears on both sides of fold")

    log(f"[fedos] outer-eval-exclude: eval_feeds={partition['eval_feeds_count']:,}, "
        f"eval_users={partition['excluded_users_count']:,}, excluded_feeds={partition['excluded_feeds_count']:,}, "
        f"train_pool_feeds={partition['train_pool_feeds_count']:,}, "
        f"fit_rows={partition['train_pool_candidates_count']:,}/{val.n_candidates:,}")
    log(f"feeds of not-logged-in sessions in train_pool, one group each: {int((pool_user_ids == 0).sum())}")

    with tf32_matmul(True):
        scores_before = predict(build_ranker(checkpoint).to(val.device), val)
        val_scores = np.zeros(val.n_candidates, np.float32)
        test_scores = np.zeros(test.n_candidates, np.float32)
        reports = []
        started = time.time()
        for fold, (training, held_out) in enumerate(folds):
            per_seed = []
            for s in range(recipe.seeds):
                model = finetune_mod.train_fold_model(
                    checkpoint, val, training, finetune_mod.SEED_STRIDE * fold + s, recipe,
                )
                held_out_scores = predict(model, val, held_out)
                val_scores += held_out_scores / recipe.seeds
                val_scores += predict(model, val, excluded_feeds) / (recipe.n_folds * recipe.seeds)
                test_scores += predict(model, test) / (recipe.n_folds * recipe.seeds)
                per_seed.append(feed_ndcg(held_out_scores, val, held_out))
                del model
            report = FoldReport(
                fold, len(training), len(held_out), feed_ndcg(scores_before, val, held_out),
                per_seed, feed_ndcg(val_scores, val, held_out), (time.time() - started) / 60,
            )
            reports.append(report)
            log(f"fold {fold}: {report.n_training_feeds:,} feeds to learn from, {report.n_held_out_feeds:,} held out; "
                f"held-out NDCG {report.held_out_ndcg_before:.4f} before, {report.held_out_ndcg_after:.4f} after "
                f"(per seed {', '.join(f'{x:.4f}' for x in per_seed)}); {report.minutes:.1f} min")

    result = FinetuneResult(
        val_scores, test_scores,
        val_ndcg_before=ndcg(scores_before, val.targets, val.candidate_offsets, val.feed_sizes),
        val_ndcg_after=ndcg(val_scores, val.targets, val.candidate_offsets, val.feed_sizes),
        folds=reports,
    )
    extra_metrics = {
        "eval_ndcg_before": feed_ndcg(scores_before, val, eval_feeds_idx),
        "eval_ndcg_after": feed_ndcg(val_scores, val, eval_feeds_idx),
        "pool_ndcg_before": feed_ndcg(scores_before, val, train_pool_feeds),
        "pool_ndcg_after_oof": feed_ndcg(val_scores, val, train_pool_feeds),
    }
    log(f"val NDCG (all): {result.val_ndcg_after:.5f} after outer-FT, {result.val_ndcg_before:.5f} before")
    log(f"val NDCG (train_pool OOF): {extra_metrics['pool_ndcg_after_oof']:.5f} after, "
        f"{extra_metrics['pool_ndcg_before']:.5f} before")
    log(f"EVAL NDCG (pure 5-fold mean): {extra_metrics['eval_ndcg_after']:.5f} after, "
        f"{extra_metrics['eval_ndcg_before']:.5f} before")
    return result, extra_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="member checkpoint as it left training")
    parser.add_argument("--member", required=True)
    parser.add_argument("--recipe", type=Path, required=True, help="fine-tune recipe")
    parser.add_argument("--out-dir", type=Path, required=True, help="local run folder")
    parser.add_argument("--drive-dir", type=Path, required=True, help="Drive folder of the member")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--outer-eval-exclude", action="store_true",
                        help="exclude EVAL feeds and their user_id > 0 from GroupKFold and extras scaling")
    parser.add_argument("--eval-feeds", type=Path, default=None,
                        help="EVAL feed_id list for --outer-eval-exclude (default: eval_feeds_10791.txt)")
    args = parser.parse_args()

    recipe = load_finetune_recipe(args.recipe)
    file_tag = recipe.file_tag
    if args.outer_eval_exclude and not file_tag.endswith("_outerft"):
        file_tag = f"{file_tag}_outerft"
    done_file = args.drive_dir / f"ft_done_{file_tag}.json"
    if done_file.exists():
        print(f"[fedos] fine-tune {args.member} ({file_tag}): already done", flush=True)
        return 0
    stem = f"nn_{args.member}_{file_tag}"
    targets = {"val": args.out_dir / "predictions" / f"{stem}_val_oof.npy",
               "test": args.out_dir / "predictions" / f"{stem}_test.npy"}
    log_file = args.out_dir / "logs" / f"{args.member}_{file_tag}_ft.log"
    for target in targets.values():
        target.unlink(missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    eval_feeds_path = None
    if args.outer_eval_exclude:
        eval_feeds_path = args.eval_feeds or default_eval_feeds_path()
        if not eval_feeds_path.is_file():
            raise FileNotFoundError(f"eval feeds file not found: {eval_feeds_path}")

    with open(log_file, "a") as handle:
        def log(line: str) -> None:
            print(line, flush=True)
            handle.write(line + "\n")
            handle.flush()

        started = time.time()
        log(f"==== {time.ctime()} [fedos] fine-tune of {args.member} from {args.checkpoint}")
        log(f"recipe {args.recipe}: {asdict(recipe)} (file_tag={file_tag}, outer_eval_exclude={args.outer_eval_exclude})")
        checkpoint = read_checkpoint(args.checkpoint)
        partition = None
        extra_metrics = None
        if args.outer_eval_exclude:
            val, test, partition, _ = load_outer_finetune_splits(
                checkpoint.config.view, args.device, extras=EXTRAS_NO_ENCODER, eval_feeds_path=eval_feeds_path,
            )
            log(val.summary())
            log(test.summary())
            log(f"extra features ({len(EXTRAS_NO_ENCODER)}): {list(EXTRAS_NO_ENCODER)}")
            result, extra_metrics = finetune_outer_excluded(checkpoint, val, test, recipe, partition, log)
        else:
            val, test = load_finetune_splits(checkpoint.config.view, args.device, extras=EXTRAS_NO_ENCODER)
            log(val.summary())
            log(test.summary())
            log(f"extra features ({len(EXTRAS_NO_ENCODER)}): {list(EXTRAS_NO_ENCODER)}")
            result = finetune(checkpoint, val, test, recipe, log)
        for split, scores in (("val", result.val_scores), ("test", result.test_scores)):
            save_scores(targets[split], scores)
            log(f"{split} -> {targets[split]}")
        device = torch.device(args.device)
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        minutes = (time.time() - started) / 60
        log(f"done in {minutes:.1f} min, peak GPU memory {peak:.1f} GiB")

    outputs = {}
    for local in targets.values():
        atomic_copy(local, args.drive_dir / "predictions" / local.name)
        outputs[f"predictions/{local.name}"] = sha256(local)
    atomic_copy(log_file, args.drive_dir / log_file.name)
    report = {"member": args.member, "file_tag": file_tag, "recipe": asdict(recipe),
              "extras": list(EXTRAS_NO_ENCODER), "val_ndcg_before": result.val_ndcg_before,
              "val_ndcg_after_oof": result.val_ndcg_after, "minutes": round(minutes, 1),
              "folds": [asdict(f) for f in result.folds], "files": outputs,
              "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.outer_eval_exclude and partition is not None and extra_metrics is not None:
        report.update({
            "outer_eval_exclude": True,
            "eval_feeds_file": str(eval_feeds_path),
            "eval_feeds_sha256": sha256(eval_feeds_path),
            "eval_feeds_count": partition["eval_feeds_count"],
            "excluded_users_count": partition["excluded_users_count"],
            "excluded_feeds_count": partition["excluded_feeds_count"],
            "train_pool_feeds_count": partition["train_pool_feeds_count"],
            "train_pool_candidates_count": partition["train_pool_candidates_count"],
            "scaling_fit_rows": partition["train_pool_candidates_count"],
            **extra_metrics,
        })
    tmp = done_file.with_name(done_file.name + ".part")
    tmp.write_text(json.dumps(report, indent=1, default=str))
    os.replace(tmp, done_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
