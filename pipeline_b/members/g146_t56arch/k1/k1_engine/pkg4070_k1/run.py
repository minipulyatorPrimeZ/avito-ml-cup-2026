"""Run fixed K1 variants with the frozen val/test recipe from the first 4070 package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
import zipfile

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE.parent / "pkg4070_d29_ft"))
import run as baseline
from run import (GIB, KEYS, DENSE, Z_BASE, Z_REL, choose_data_root, verify_raw,
                 release_inputs, require_ram, guard_training_ram, run_lock, sha,
                 read_raw, write_json, write_parquet, predict_fp32, fit_fold,
                 fold_indices, score_eval, paired_interval, normalization_stats,
                 release_memory, runtime, nh, data, t3)
import numpy as np
import polars as pl
import psutil
import torch

PERIOD_REL = ("ih_vt_n", "pop_win3h_rate", "covis_vt_sum50")
SUFFIX = ("rk", "z", "dmax")
PERIOD_BASE = (
    "cand_vt", "cand_same_rate", "cand_other_rate", "pop_win3h_rate", "pop_day_rate",
    *(f"{kind}_vt_{event}" for kind in ("ih", "ch") for event in ("n", "e1", "e2", "e3", "e4", "eo")),
    *(f"covis_vt_{kind}{length}" for length in (50, 10) for kind in ("sum", "max")),
)
PERIOD = PERIOD_BASE + tuple(f"{name}_{suffix}" for name in PERIOD_REL for suffix in SUFFIX)


def extract(source, out):
    if source.is_dir():
        root = source
    else:
        root = out / "inputs"
        root.mkdir(exist_ok=True)
        with zipfile.ZipFile(source) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 4 * GIB:
                raise ValueError("Input exceeds the package extraction budget")
            payload = archive.read("MANIFEST.json")
            manifest = json.loads(payload)
            names = list(manifest["files"])
            if sorted(names + ["MANIFEST.json"]) != sorted(archive.namelist()):
                raise ValueError("Unexpected ZIP members")
            for name in names:
                if (not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name)
                        or set(PurePosixPath(name).parts) & {"..", "."}):
                    raise ValueError(f"Invalid input path: {name}")
                target = root / name
                if target.resolve() != target:
                    raise ValueError(f"Redirected input path: {name}")
                if not target.is_file() or sha(target) != manifest["files"][name]:
                    archive.extract(name, root)
            (root / "MANIFEST.json").write_bytes(payload)
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if sha(root / name) != expected:
            raise ValueError(f"Input digest differs: {name}")
    return root, manifest


def names_for(saved, arm):
    features = saved["features"]
    if arm != "D":
        return features
    return [name for name in features if name not in PERIOD] + [
        f"{name}_{d}" for d in ("past", "future") for name in PERIOD_BASE
    ] + [f"{name}_{d}_{suffix}" for d in ("past", "future") for name in PERIOD_REL for suffix in SUFFIX]


def with_sidecar(part, path, columns, smoke_ids, aliases=None):
    side = pl.read_parquet(path, columns=[*KEYS, *columns])
    if smoke_ids is not None:
        side = side.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
    if not part.select(KEYS).equals(side.select(KEYS).cast(part.select(KEYS).schema)):
        raise ValueError(f"Sidecar candidate keys differ: {path.name}")
    return part.with_columns(side[source].alias(target) for source, target in zip(columns, aliases or columns))


def feed_dataset(inputs, root, split, saved, arm, private=False, smoke_ids=None,
                 native=False, zero=False, dataset_type=nh.FeedData, *, stream_features=False):
    cfg = dict(data_dir=str(root), cache_dir=str(inputs / "cache"))
    features = names_for(saved, arm)
    raw = read_raw(root, split, smoke_ids)
    paths = data.part_files(root / split)
    if smoke_ids is not None:
        paths = paths[:1]
    ordered_features = None
    if native:
        part_table = data.load_cached(split, n_files=len(paths), cfg=cfg, version="v1")
        if smoke_ids is not None:
            part_table = part_table.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
    else:
        parts = []
        fields = ["feed_id", "item_id", "user_id", "cand_idx", "category_id", "f1"]
        if split == "val":
            fields.append("target")
        common_only = stream_features and zero and arm == "K" and not private
        if stream_features and not zero:
            ordered_raw = raw.select("feed_id", pl.col("item_id").list.len().alias("length")).sort("feed_id")
            feed_ids = ordered_raw["feed_id"].to_numpy()
            offsets = np.r_[0, ordered_raw["length"].to_numpy().cumsum(dtype=np.int64)]
            ordered_features = np.empty((offsets[-1], len(features)), dtype=np.float32, order="F")
        model_features = [f"f{i}" for i in range(1, 6)] if common_only or ordered_features is not None else features
        selected = list(dict.fromkeys([*model_features, *fields]))
        for path in paths:
            part = pl.read_parquet(inputs / "cache" / split / "v1" / path.name,
                                   columns=selected if common_only else None)
            if smoke_ids is not None:
                part = part.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
            part = part.sort(*KEYS[:2])
            if private and arm not in ("D", "P"):
                part = with_sidecar(part, inputs / "private" / path.name, PERIOD_BASE, smoke_ids)
            if not common_only:
                part = data.add_relative(part, data.REL_COLS + data.V1_REL_COLS)
            if arm in ("Z", "H", "ZH"):
                cols = (*Z_BASE, *Z_REL) if "Z" in arm else ()
                aliases = cols
                if "H" in arm:
                    cols, aliases = (*cols, DENSE), (*aliases, "ih_tr_n")
                part = with_sidecar(part, inputs / "columns" / split / path.name, cols, smoke_ids, aliases)
            if arm == "P":
                part = part.with_columns(pl.lit(0.0, dtype=pl.Float32).alias(n) for n in PERIOD)
            if arm == "D":
                forward = "limited" if private else "future"
                columns = [f"{n}_{d}" for d in ("past", forward) for n in PERIOD_BASE]
                aliases = [f"{n}_{d}" for d in ("past", "future") for n in PERIOD_BASE]
                part = with_sidecar(part, inputs / "direction" / split / path.name, columns, smoke_ids, aliases)
                relative = [f"{n}_{d}" for n in PERIOD_REL for d in ("past", "future")]
                part = data.add_relative(part, relative)
            if ordered_features is not None:
                # Match FeedData's (feed_id, cand_idx) order and Float32
                # conversion without retaining a second copy of the cache.
                feeds = np.searchsorted(feed_ids, part["feed_id"].to_numpy())
                rows = offsets[feeds] + part["cand_idx"].to_numpy()
                for column, name in enumerate(features):
                    ordered_features[rows, column] = part[name].cast(pl.Float32).to_numpy()
            parts.append(part.select(selected))
            require_ram()
        part_table = pl.concat(parts, how="vertical_relaxed")
    dataset = dataset_type(split, cfg, feats=features, common=True, raw=raw, cache=part_table,
                           tabular=not zero and ordered_features is None)
    if ordered_features is not None:
        dataset.x = ordered_features
    return dataset


def remap(saved, features):
    if features == saved["features"]:
        return saved
    old = saved["features"]
    lookup = {name: i for i, name in enumerate(old)}
    src = [lookup[name] for name in features if name in lookup]
    dst = [i for i, name in enumerate(features) if name in lookup]
    oldn, newn = len(old), len(features)
    source = src + [i + oldn for i in src]
    target = dst + [i + newn for i in dst]
    ema = dict(saved["ema"])
    for key, offset in (("numeric.weight", 0), ("mlp.0.weight", 448)):
        matrix = ema[key]
        width = matrix.shape[1] + 2 * (newn - oldn)
        replacement = matrix.new_zeros((matrix.shape[0], width))
        replacement[:, :offset] = matrix[:, :offset]
        replacement[:, offset + 2 * newn:] = matrix[:, offset + 2 * oldn:]
        replacement[:, [i + offset for i in target]] = matrix[:, [i + offset for i in source]]
        ema[key] = replacement
    norm = dict(saved["a2_normalization"], features=features)
    for key, fill in (("mean", 0), ("std", 1), ("v0_mask", False)):
        norm[key] = [norm[key][lookup[name]] if name in lookup else fill for name in features]
    return dict(saved, features=features, ema=ema, a2_normalization=norm)


def snapshot_mask(network, features):
    inactive = torch.tensor([name in PERIOD for name in features], device=network.numeric.weight.device)
    weights = torch.cat((inactive, inactive))
    width = len(weights)
    with torch.no_grad():
        network.numeric.weight[:, :width].masked_fill_(weights, 0)
        network.mlp[0].weight[:, 448:448 + width].masked_fill_(weights, 0)


native_new_model = baseline.new_model


def new_model(saved, recipe, device, fold):
    if not saved.get("tab53n"):
        return native_new_model(saved, recipe, device, fold)
    torch.manual_seed(recipe["nn_finetune_seed"] * 100 + fold)
    network = t3.make_model(len(saved["features"]), True, recipe).to(device)
    network.load_state_dict(saved["ema"], strict=True)
    snapshot_mask(network, saved["features"])
    return network


baseline.new_model = new_model


def normalize(val, ids, saved, arm):
    mean, std = normalization_stats(val, ids)
    norm = saved["a2_normalization"]
    take = (np.asarray([name not in PERIOD for name in val.feats], bool)
            if saved.get("tab53n") else np.asarray(norm["v0_mask"], bool))
    mean[take] = np.asarray(norm["mean"], np.float32)[take]
    std[take] = np.asarray(norm["std"], np.float32)[take]
    if arm == "P":
        idx = [val.feats.index(c) for c in PERIOD]
        mean[idx], std[idx] = 0, 1
    return mean, std


def eval_frame(ds, predictions, folds):
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete or nonfinite val score")
    return ds.frame.with_columns(
        pl.Series("score", predictions),
        pl.Series("_es", np.repeat(folds["es_release"].to_numpy(), ds.lens)),
    ).select("feed_id", "item_id", "score", "target", "_es")


def run_arm(arm, inputs, root, out, folds, saved, recipe, device, batch, private, *,
            load_dataset=feed_dataset, build_network=None, save_normalization=False, fit_network=fit_fold):
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    val = load_dataset(inputs, root, "val", saved, arm)
    arm_saved = remap(saved, val.feats)
    if not val.frame["feed_id"].unique(maintain_order=True).equals(folds["feed_id"]):
        raise ValueError("Val feed order differs from the frozen release")
    oof = np.full(len(val.frame), np.nan, dtype=np.float32)
    networks = []
    for fold in range(5):
        ids = fold_indices(folds, fold)
        mean, std = normalize(val, ids[0], arm_saved, arm)
        network = None if build_network is None else build_network(val, ids[0], arm_saved, recipe, device, fold)
        network = fit_network(val, ids, mean, std, arm_saved, recipe, device, fold, batch,
                           out / "folds" / f"fold_{fold + 1}.pt", network=network)
        oof[nh.row_indices(val, ids[2])] = predict_fp32(network, val, ids[2], mean, std, batch, device)
        networks.append((network.cpu(), mean, std))
        release_memory(device)
    if save_normalization:
        runtime.save(out / "normalization.pt", [dict(mean=torch.from_numpy(mean), std=torch.from_numpy(std))
                                                for _, mean, std in networks])
    frame = eval_frame(val, oof, folds)
    scores, groups = score_eval(frame, folds)
    write_parquet(frame, out / "val_pred.parquet")
    del frame, val, oof
    release_memory(device)

    scenarios = {"regular": scores}
    if private:
        stress = load_dataset(inputs, root, "val", saved, arm, private=True)
        oof = np.full(len(stress.frame), np.nan, dtype=np.float32)
        for fold, (network, mean, std) in enumerate(networks):
            ids = fold_indices(folds, fold)[2]
            oof[nh.row_indices(stress, ids)] = predict_fp32(network.to(device), stress, ids, mean, std, batch, device)
            network.cpu()
            release_memory(device)
        frame = eval_frame(stress, oof, folds)
        write_parquet(frame, out / "val_private_sim_pred.parquet")
        scenarios["private_sim"], _ = score_eval(frame, folds)
        del frame, stress, oof
        release_memory(device)

    test = load_dataset(inputs, root, "test", saved, arm)
    ids = np.arange(len(test.lens))
    pred = np.zeros(len(test.frame), np.float32)
    for network, mean, std in networks:
        pred += predict_fp32(network.to(device), test, ids, mean, std, batch, device) / 5
        network.cpu()
        release_memory(device)
    if not np.isfinite(pred).all():
        raise ValueError("Incomplete or nonfinite test score")
    write_parquet(test.frame.with_columns(pl.Series("score", pred)).select("feed_id", "item_id", "score", "f1"),
                  out / "test_pred.parquet")
    return dict(seconds=round(time.monotonic() - started, 1), eval_feeds=len(groups),
                peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20)), scenarios, groups


def zero_shot(inputs, root, out, folds, saved, recipe, device, batch, *, load_dataset=feed_dataset):
    out.mkdir(parents=True, exist_ok=True)
    network = new_model(saved, recipe, device, 0)
    mean, std = np.zeros(len(saved["features"]), np.float32), np.ones(len(saved["features"]), np.float32)
    for split in ("val", "test"):
        test = load_dataset(inputs, root, split, saved, "K", zero=True)
        scores = predict_fp32(network, test, np.arange(len(test.lens)), mean, std, batch, device)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite zero-shot score")
        if split == "val":
            frame = eval_frame(test, scores, folds)
        else:
            frame = test.frame.with_columns(pl.Series("score", scores)).select("feed_id", "item_id", "score", "f1")
        write_parquet(frame, out / f"{split}_pred.parquet")
        del test, frame
        release_memory(device)


def open_cohort(inputs, root, cohort, dry):
    recipe = json.loads((PACKAGE.parent / "pkg4070_d29_ft" / "k1s3.json").read_text())
    recipe.update(nn_seed=cohort["pre_seed"], nn_finetune_seed=cohort["ft_seed"],
                  nn_pretrain_epochs=cohort["epoch"])
    saved = torch.load(inputs / cohort["checkpoint"], map_location="cpu", weights_only=True)
    if cohort.get("tab53n"):
        saved["tab53n"] = True
    options = dict(saved["nn_options"])
    if options.pop("t3_no_f", False):
        raise ValueError("The checkpoint disables the common features")
    if (saved["a2_arm"] != "P0" or list(saved["files"]) != list(range(512))
            or len(saved["features"]) != 104 or options != nh.nn_options(recipe)
            or saved["epochs"] != cohort["epoch"]
            or saved["a2_normalization"]["features"] != saved["features"]):
        raise ValueError(f"Checkpoint is incompatible with the K1 recipe: {cohort['name']}")
    return saved, recipe, release_inputs(inputs, root, saved, dry)


def smoke(arms, inputs, root, cohort, saved, recipe, folds, private):
    device = torch.device("cpu")
    smoke_ids = folds["feed_id"]
    fit, _, _ = fold_indices(folds, 0)
    ids = np.arange(len(smoke_ids))
    native = feed_dataset(inputs, root, "val", saved, "K", smoke_ids=smoke_ids,
                          native=True)
    native_mean, native_std = baseline.fit_normalization(native, fit, saved)
    if saved.get("tab53n"):
        norm = saved["a2_normalization"]
        keep = [i for i, name in enumerate(saved["features"]) if name not in PERIOD]
        native_mean[keep] = np.asarray(norm["mean"], np.float32)[keep]
        native_std[keep] = np.asarray(norm["std"], np.float32)[keep]
    torch.manual_seed(recipe["nn_finetune_seed"] * 100)
    model = t3.make_model(len(saved["features"]), True, recipe)
    model.load_state_dict(saved["ema"], strict=True)
    if saved.get("tab53n"):
        # Match the native TAB53n FT initialization, preserving live tabular weights.
        indexes = [i for i, name in enumerate(saved["features"]) if name in PERIOD]
        indexes += [i + len(saved["features"]) for i in indexes]
        with torch.no_grad():
            model.numeric.weight[:, indexes] = 0
            model.mlp[0].weight[:, [448 + i for i in indexes]] = 0
    else:
        model.zero_tabular()
    expected = runtime.predict(model, native, ids, native_mean, native_std, 16, device)
    results = {}
    for arm in arms:
        val = feed_dataset(inputs, root, "val", saved, arm, smoke_ids=smoke_ids)
        arm_saved = remap(saved, val.feats)
        mean, std = normalize(val, fit, arm_saved, arm)
        model = new_model(arm_saved, recipe, device, 0)
        before = predict_fp32(model, val, ids, mean, std, 16, device)
        if arm in ("K", "T"):
            for received, want in zip(val.batch(ids[:16], mean, std), native.batch(ids[:16], native_mean, native_std)):
                torch.testing.assert_close(received, want, rtol=0, atol=0)
            np.testing.assert_array_equal(before, expected)
        if arm == "P":
            columns = [val.feats.index(c) for c in PERIOD]
            _, _, x, *_ = val.batch(ids[:16], mean, std)
            assert not x[..., columns + [i + len(val.feats) for i in columns]].count_nonzero()
        if not np.isfinite(before).all():
            raise ValueError(f"Nonfinite CPU logits for {arm}")
        test_ids = pl.read_parquet(data.part_files(root / "test")[0], columns=["feed_id"]).head(16)["feed_id"]
        test = feed_dataset(inputs, root, "test", saved, arm, smoke_ids=test_ids)
        assert np.isfinite(predict_fp32(model, test, np.arange(len(test_ids)), mean, std, 16, device)).all()
        if private:
            stress = feed_dataset(inputs, root, "val", saved, arm, private=True, smoke_ids=smoke_ids)
            assert np.isfinite(predict_fp32(model, stress, ids[:16], mean, std, 16, device)).all()
            del stress
        opt = torch.optim.Adam(model.parameters(), lr=recipe["nn_finetune_lr"])
        old = next(model.parameters()).detach().clone()
        runtime.STEPS_LIMIT = 1
        runtime.train_epoch(model, val, fit[:16], mean, std, 16, device, opt, grad_clip=recipe["nn_grad_clip"])
        assert not torch.equal(old, next(model.parameters()))
        results[arm] = dict(feeds=len(ids), candidates=len(before), test_feeds=len(test_ids),
                            max_abs_logit_delta=float(np.max(np.abs(before - expected))),
                            adam_step=True, private_sim=private, features=len(val.feats))
        print(f"DRY {cohort['name']}.{arm}: {results[arm]}", flush=True)
    return results


def run_attempt(inputs, root, out, manifest, selected, batch, device, *,
                train_arm=run_arm, include_checkpoints=False):
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    snapshot_control = None
    for cohort in manifest["cohorts"]:
        cohort_dir = out / cohort["name"]
        saved, recipe, folds = open_cohort(inputs, root, cohort, None)
        private = manifest.get("private_sim", False)
        arms = [arm for arm in cohort["arms"] if selected is None or arm in selected]
        snapshot = cohort.get("pairing") == "snapshot"
        if not arms or ("K" not in arms and not snapshot):
            raise ValueError("Each experiment requires paired K")
        summaries[cohort["name"]] = {}
        for arm in arms:
            release_memory(device)
            torch.cuda.reset_peak_memory_stats()
            print(f"{cohort['name']} {arm} Adam={recipe['nn_finetune_lr']} batch={batch} seed={cohort['ft_seed']}", flush=True)
            metrics, scenarios, groups = train_arm(arm, inputs, root, cohort_dir / arm, folds, saved, recipe,
                                                    device, batch, private)
            if arm == "K":
                control = scenarios
                if snapshot:
                    snapshot_control = scenarios
            elif snapshot:
                control = snapshot_control
                if control is None:
                    raise ValueError("Snapshot control must run first")
            for name, scores in scenarios.items():
                metrics[name] = {"LASTVAL_EVAL": float(scores.mean()),
                                 "vs_K": paired_interval(scores, control[name], groups)}
            summaries[cohort["name"]][arm] = metrics
        if cohort.get("zero"):
            zero_shot(inputs, root, out / "zero" / cohort["zero"], folds, saved, recipe, device, batch)
        if "reference" in cohort:
            k = summaries[cohort["name"]]["K"]["regular"]["LASTVAL_EVAL"]
            summaries[cohort["name"]]["K_reference"] = dict(value=cohort["reference"], tolerance=.0003,
                                                           passed=abs(k - cohort["reference"]) <= .0003)
    paths = list(out.rglob("*_pred.parquet"))
    if include_checkpoints:
        paths.extend(out.rglob("*.pt"))
    artifacts = {path.relative_to(out.parent).as_posix(): sha(path) for path in sorted(paths)}
    summary = dict(profile=manifest["profile"], batch=batch, accumulation=128 // batch,
                   EVAL_previously_examined=True, cohorts=summaries, artifacts=artifacts)
    write_json(out.parent / "RESULT.json", summary)
    print(json.dumps(summary), flush=True)


def execute(args, out, *, smoke_run=smoke, attempt=run_attempt, extra_code=()):
    require_ram()
    inputs, manifest = extract(args.input.resolve(), out)
    root = choose_data_root(args.data_root)
    verify_raw(root, manifest)
    selected = args.arms.split(",") if args.arms else None
    if selected is not None:
        avail = set().union(*(cohort["arms"] for cohort in manifest["cohorts"]))
        if "K" not in selected or len(selected) != len(set(selected)) or not set(selected) <= avail:
            raise ValueError(f"Select K and distinct arms from {sorted(avail)}")
    if args.preflight_only or args.dry_run:
        dry = {}
        for cohort in manifest["cohorts"]:
            saved, recipe, folds = open_cohort(inputs, root, cohort, args.dry_run)
            if args.dry_run:
                arms = [arm for arm in cohort["arms"] if selected is None or arm in selected]
                dry[cohort["name"]] = smoke_run(arms, inputs, root, cohort, saved, recipe, folds,
                                                manifest.get("private_sim", False))
        if args.dry_run:
            write_json(out / "DRY_RUN.json", dict(cohorts=dry, cuda_initialized=torch.cuda.is_initialized(),
                                                rss_bytes=psutil.Process().memory_info().rss))
        else:
            print("PREFLIGHT OK", flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires the existing CUDA/BF16 Python")
    signature_path = out / "RUN_INPUTS.json"
    signatures = (PACKAGE / "run.py", PACKAGE.parent / "pkg4070_d29_ft" / "SHA256SUMS")
    signature = {"manifest": sha(inputs / "MANIFEST.json"), "data_root": str(root), "arms": selected,
                 "code": [sha(path) for path in (*signatures, *extra_code)], "requested_batch": args.batch}
    if signature_path.is_file() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Run inputs or code changed; use a fresh --out")
    write_json(signature_path, signature)
    torch.cuda.init()
    guard_training_ram()
    runtime.AMP = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    marker = out / "BATCH128_OOM.json"
    if args.batch == 128 and not marker.exists():
        try:
            attempt(inputs, root, out / "batch128", manifest, selected, 128, device)
            return
        except torch.OutOfMemoryError as error:
            write_json(marker, {"oom": str(error)})
            print("CUDA OOM: repeating all paired arms at batch 64 x 2", flush=True)
        release_memory(device)
    attempt(inputs, root, out / "batch64x2", manifest, selected, 64, device)


def main(executor=execute):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--batch", type=int, choices=(128, 64), default=128)
    parser.add_argument("--arms")
    parser.add_argument("--dry-run", type=int, choices=(200,))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        executor(args, out)


if __name__ == "__main__":
    main()
