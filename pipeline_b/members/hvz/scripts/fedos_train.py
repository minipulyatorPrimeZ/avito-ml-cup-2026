"""fedos: resumable training of one hivaze member (Colab).

The step loop is the one of ``avito_ranker.training.train._run_steps`` (same
batches, same cooldown draws, same holdout choice of the kept weights). What is
added:

* a full-state checkpoint every ``--ckpt-minutes`` minutes (and/or every
  ``--ckpt-steps`` steps): model, both optimisers (AdamW, Muon), the generator
  and plan of the cooldown exploration batches, the best holdout weights, the
  loss accumulators and the CPU/CUDA random states;
* the checkpoint is written locally and mirrored to ``--drive-dir``
  (``state.pt``, previous one kept as ``state.prev.pt``, a small ``state.json``
  for the notebook);
* a new start of the same command resumes from the checkpoint;
* SIGINT/SIGTERM: the step in progress is finished, the state is saved and
  the script exits with code 3 (``--stop-after-steps`` does the same on
  purpose, for the smoke test);
* ``--skip-val-evals``: the evaluations every ``eval_every`` steps score only
  the holdout (the val NDCG there is a log line; the kept weights and the final
  val/test predictions are the same);
* at the end: checkpoint, log and train-only val/test predictions in the
  layout of the package (``checkpoints/``, ``logs/``, ``predictions/``) are
  copied to ``--drive-dir`` and ``done.json`` (with sha256) is written there.

Exit codes: 0 done, 3 paused (state saved, run again to continue), other = error.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from avito_ranker.data.flatten import feed_offsets, read_feeds, rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg
from avito_ranker.model import save_checkpoint
from avito_ranker.paths import path
from avito_ranker.training import train as T
from avito_ranker.training.cooldown import position_weight
from avito_ranker.training.optim import set_learning_rate


def _cosine_position_weight_fallback(step: int, total_steps: int, start: float, end: float) -> float:
    progress = min(max(step / max(1, total_steps - 1), 0.0), 1.0)
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))


def schedule_position_weight(schedule, step: int, total_steps: int, recipe: T.TrainingRecipe) -> float:
    """Compute per-step position-loss weight for both linear cooldown and cosine decay schedules."""
    decay = str(getattr(recipe, "position_decay", "cooldown")).lower()
    if decay == "cosine":
        from avito_ranker.training import cooldown as _cooldown
        cosine_fn = getattr(_cooldown, "cosine_position_weight", _cosine_position_weight_fallback)
        return cosine_fn(step, total_steps, recipe.position_weight, recipe.position_weight_end)
    if decay in ("cooldown", "linear", ""):
        return position_weight(schedule, step, recipe.position_weight, recipe.position_weight_end)
    raise ValueError(f"Unsupported recipe.position_decay={decay!r}; expected 'cooldown' or 'cosine'")
from avito_ranker.training.predict import predict, save_scores, tf32_matmul

STATE_VERSION = 1
EXIT_PAUSED = 3
TIMING_SKIP_STEPS = 20          # first steps of a segment (kernel selection) are left out of the speed estimate

_stop_requested = False


def _request_stop(signum, frame):  # noqa: ARG001
    global _stop_requested
    _stop_requested = True
    print(f"[fedos] signal {signum}: the current step finishes, the state is saved, then the run pauses", flush=True)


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


def atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_text(text)
    os.replace(tmp, dst)


def atomic_save_npy(dst: Path, array: np.ndarray) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as handle:
        np.save(handle, np.ascontiguousarray(array, dtype=np.float32))
    os.replace(tmp, dst)


MAX_HEALTHY_STEP_LOSS = 20.0


def _check_step_loss_health(loss: torch.Tensor, step: int) -> float:
    fn = getattr(T, "check_step_loss_health", None)
    if callable(fn):
        return float(fn(loss, step))
    val = float(loss.detach())
    if not math.isfinite(val) or val > MAX_HEALTHY_STEP_LOSS:
        raise RuntimeError(
            f"Unhealthy training loss at step {step}: {val!r} "
            f"(expected finite and <= {MAX_HEALTHY_STEP_LOSS:g})"
        )
    return val


def _format_ssmax_log(model: torch.nn.Module) -> str | None:
    fn = getattr(T, "format_ssmax_log", None)
    if callable(fn):
        return fn(model)
    parts = []
    for idx, blk in enumerate(getattr(model, "set_blocks", ())):
        attn = getattr(blk, "attention", None)
        s = getattr(attn, "ssmax_s", None)
        if s is not None:
            vals = ", ".join(f"{v:.4f}" for v in s.detach().float().cpu().tolist())
            parts.append(f"set{idx}=[{vals}]")
    return ("ssmax_s " + " ".join(parts)) if parts else None


def _parse_es_fracs(spec: str) -> list[tuple[float, str]]:
    items = [part.strip() for part in str(spec or "").split(",") if part.strip()]
    parsed: list[tuple[float, str]] = []
    seen_tags: set[str] = set()
    for raw in items:
        val = float(raw)
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"--dump-es-fracs value {raw!r} must be finite and in (0, 1]")
        pct = val * 100.0
        tag = f"{int(round(pct)):03d}" if abs(pct - round(pct)) < 1e-6 else f"{val:g}".replace(".", "p")
        if tag in seen_tags:
            raise ValueError(f"Duplicate fraction tag {tag!r} in --dump-es-fracs={spec!r}")
        seen_tags.add(tag)
        parsed.append((val, tag))
    return sorted(parsed, key=lambda item: item[0])


def _ndcg_at_k(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray, k: int) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    n_feeds = len(sizes)
    feed_of_row = np.repeat(np.arange(n_feeds), sizes)
    order = np.lexsort((targets, -scores, feed_of_row))
    sorted_targets = targets[order]
    position = np.arange(len(order)) - np.repeat(offsets, sizes)
    discount = 1.0 / np.log2(position + 2.0)
    in_topk = (position < k).astype(np.float64)
    dcg = np.bincount(feed_of_row, weights=sorted_targets * discount * in_topk, minlength=n_feeds)
    n_positive = np.bincount(feed_of_row, weights=targets, minlength=n_feeds)
    ideal_targets = (position < np.repeat(np.minimum(n_positive, float(k)), sizes)).astype(np.float64)
    ideal_dcg = np.bincount(feed_of_row, weights=ideal_targets * discount, minlength=n_feeds)
    out = np.ones(n_feeds, dtype=np.float64)
    has_pos = ideal_dcg > 0
    out[has_pos] = dcg[has_pos] / ideal_dcg[has_pos]
    return float(out.mean())


def _load_es_spec(es_feeds_path: Path, val) -> dict:
    raw_bytes = Path(es_feeds_path).read_bytes()
    ids_list = [int(tok) for tok in raw_bytes.decode("utf-8").split()]
    if not ids_list:
        raise ValueError(f"--es-feeds file {es_feeds_path} is empty")
    es_ids = np.array(ids_list, dtype=np.int64)
    if len(np.unique(es_ids)) != len(es_ids):
        raise ValueError(f"--es-feeds file {es_feeds_path} contains duplicate feed_ids")
    val_feeds = read_feeds("val")
    val_feed_ids = val_feeds["feed_id"].to_numpy().astype(np.int64)
    val_fidx = val_feeds["fidx"].to_numpy().astype(np.int64)
    if len(val_feed_ids) != val.n_feeds or not np.array_equal(val_fidx, np.arange(val.n_feeds, dtype=np.int64)):
        raise ValueError(f"val feed table mismatch with SplitTensors: {len(val_feed_ids)} vs {val.n_feeds}")
    mask = np.isin(val_feed_ids, es_ids)
    if int(mask.sum()) != len(es_ids):
        raise ValueError(
            f"--es-feeds matched {int(mask.sum())} of {len(es_ids)} feed_ids in val split"
        )
    if val.targets is None:
        raise ValueError("val split must include targets when --dump-es-fracs is set")
    fidx = val_fidx[mask]
    sizes = val.feed_sizes[mask].astype(np.int64)
    offsets = val.candidate_offsets[mask].astype(np.int64)
    rows = rows_of_feeds(offsets, sizes)
    return {
        "path": str(es_feeds_path),
        "canonical_sha256": hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        "fidx": fidx,
        "rows": rows,
        "sizes": sizes,
        "sub_offsets": feed_offsets(sizes),
        "targets": np.asarray(val.targets[rows], dtype=np.float64),
        "n_feeds": int(len(es_ids)),
        "n_candidates": int(len(rows)),
    }


class StateStore:
    """The resume state: written locally, mirrored to Drive, previous copy kept."""

    def __init__(self, local_dir: Path, drive_dir: Path):
        self.local = local_dir / "state.pt"
        self.drive = drive_dir / "state.pt"
        self.drive_prev = drive_dir / "state.prev.pt"
        self.info = drive_dir / "state.json"
        local_dir.mkdir(parents=True, exist_ok=True)
        drive_dir.mkdir(parents=True, exist_ok=True)

    def load(self):
        for file in (self.drive, self.drive_prev):
            if file.exists():
                try:
                    return torch.load(file, map_location="cpu", weights_only=False), file
                except Exception as error:  # a torn copy: fall back to the previous one
                    print(f"[fedos] cannot read {file}: {error}", flush=True)
        return None, None

    def save(self, state: dict) -> None:
        tmp = self.local.with_name("state.pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.local)
        if self.drive.exists():
            os.replace(self.drive, self.drive_prev)
        atomic_copy(self.local, self.drive)
        atomic_write_text(self.info, json.dumps({
            "step": state["step"], "total": state["total"], "elapsed_min": round(state["elapsed"] / 60, 1),
            "best_holdout": None if not math.isfinite(state["best_score"]) else state["best_score"],
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=1))


def build_recipe(args: argparse.Namespace) -> T.TrainingRecipe:
    recipe = T.TrainingRecipe.read(args.recipe)
    if args.epochs is not None:
        recipe = replace(recipe, epochs=args.epochs)
    if args.eval_every:
        recipe = replace(recipe, eval_every=args.eval_every)
    if recipe.holdout_feeds:
        total = T.run_length(recipe)
        if recipe.select_from_step > total:
            print(f"[fedos] run of {total} steps: select_from_step {recipe.select_from_step} -> {total}", flush=True)
            recipe = replace(recipe, select_from_step=total)
    return recipe


def data_fingerprint() -> dict:
    """What must not change between the start of a run and its resumption.

    Hashes of the values, not of the files: the feed table is rebuilt by the
    flatten step in every new session, and a refit of the exploration
    probability (not reproducible) must be caught.
    """
    feeds = read_feeds("train")
    table = hashlib.sha256()
    for column in ("fidx", "feed_id", "timestamp", "user_id", "M", "H"):
        table.update(np.ascontiguousarray(feeds[column].to_numpy()).tobytes())
    stored = np.load(path("exploration.probability"))
    exploration = hashlib.sha256(np.ascontiguousarray(stored["p_random"]).tobytes())
    exploration.update(np.ascontiguousarray(stored["fidx"]).tobytes())
    return {"exploration_p_random_sha256": exploration.hexdigest(), "train_feeds_sha256": table.hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--member", required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="local run folder (checkpoints/, logs/, predictions/)")
    parser.add_argument("--drive-dir", type=Path, required=True, help="Drive folder of this member (state, outputs)")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--ckpt-minutes", type=float, default=20.0)
    parser.add_argument("--ckpt-steps", type=int, default=0, help="also save every N steps (0 = off)")
    parser.add_argument("--stop-after-steps", type=int, default=0, help="pause after N steps of this start (smoke test)")
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--skip-val-evals", action="store_true",
                        help="intermediate evaluations score only the holdout (it chooses the kept weights); the val "
                             "NDCG of the log is skipped. predict() runs in eval mode under no_grad and draws no random "
                             "numbers, so the steps, the kept weights and the final val/test predictions do not change")
    parser.add_argument("--project-recipe", type=Path, default=None,
                        help="also report the number of steps of this recipe (speed projection in done.json)")
    parser.add_argument("--dump-es-fracs", default="",
                        help="comma-separated training fractions in (0, 1] to dump shadow VAL-ES predictions")
    parser.add_argument("--es-feeds", type=Path, default=None,
                        help="feed_id list for --dump-es-fracs (VAL-ES only; never reads EVAL)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    es_fracs = _parse_es_fracs(args.dump_es_fracs)
    if es_fracs and (args.es_feeds is None or not Path(args.es_feeds).is_file()):
        raise ValueError("--dump-es-fracs requires a valid --es-feeds file (VAL-ES feed IDs)")

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    drive_dir: Path = args.drive_dir
    done_file = drive_dir / "done.json"
    if done_file.exists():
        print(f"[fedos] {args.member}: already done ({done_file})", flush=True)
        return 0

    recipe = build_recipe(args)
    files = T.RunFiles.under(args.out_dir, args.member)
    files.log.parent.mkdir(parents=True, exist_ok=True)
    drive_log = drive_dir / files.log.name
    if drive_log.exists() and (not files.log.exists() or files.log.stat().st_size < drive_log.stat().st_size):
        shutil.copyfile(drive_log, files.log)
    log = T.RunLog(files.log)

    store = StateStore(args.out_dir / "state" / args.member, drive_dir)
    state, state_file = store.load()
    settings = {"seed": args.seed, "member": args.member, **recipe.settings()}
    fingerprint = data_fingerprint()
    if state is not None:
        if state.get("version") != STATE_VERSION or state["settings"] != settings:
            log(f"[fedos] the saved state does not belong to this recipe: {state.get('settings')} vs {settings}")
            return 2
        if state["fingerprint"] != fingerprint:
            log(f"[fedos] the data changed since the start of this run: {state['fingerprint']} vs {fingerprint}")
            return 2

    device = torch.device(args.device)
    what = f"resume from step {state['step']}" if state is not None else "start"
    log(f"==== {time.ctime()} [fedos] {what} args: {dict(variant=args.member, seed=args.seed, **recipe.settings())}")

    with tf32_matmul(True):
        run = T._prepare_run(recipe, args.seed, device, log)
        model, train, val, schedule, explorer = run.model, run.train, run.val, run.schedule, run.explorer
        holdout, total = run.plan.holdout, run.plan.total
        es_spec = _load_es_spec(args.es_feeds, val) if es_fracs else None
        es_schedule: dict[int, list[tuple[float, str]]] = {}
        for frac, tag in es_fracs:
            tstep = max(1, min(total, int(round(frac * total))))
            es_schedule.setdefault(tstep, []).append((frac, tag))
        local_es_dir = files.log.parent.parent / "es_fracs"
        drive_es_dir = drive_dir / "es_fracs"

        start_step, best_score, best_state, kept_step = 0, -math.inf, None, total
        loss_sum, loss_n, elapsed_before = 0.0, 0, 0.0
        timing = {"step_seconds": 0.0, "timed_steps": 0, "eval_seconds": 0.0, "evals": 0}
        es_dumped: set[str] = set()
        es_dumps_meta: dict[str, dict] = {}
        if state is not None:
            model.load_state_dict(state["model"])
            for optimizer, saved in zip(run.optimizers, state["optimizers"], strict=True):
                optimizer.load_state_dict(saved)
            saved = state["explorer"]
            explorer.rng.bit_generator.state = saved["rng"]
            explorer.plan, explorer.position, explorer.used = saved["plan"], saved["position"], saved["used"]
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            start_step, best_score, best_state = state["step"], state["best_score"], state["best_state"]
            kept_step, loss_sum, loss_n = state["kept_step"], state["loss_sum"], state["loss_n"]
            elapsed_before, timing = state["elapsed"], state["timing"]
            es_dumped = set(state.get("es_dumped", ()))
            es_dumps_meta = dict(state.get("es_dumps_meta", {}))
            fm_gen = getattr(run, "fm_generator", None)
            if fm_gen is not None and state.get("fm_rng") is not None:
                fm_gen.set_state(state["fm_rng"])
            log(f"[fedos] resumed from {state_file.name}: step {start_step}/{total}, "
                f"{elapsed_before / 60:.1f} min trained before, best holdout {best_score:.5f}")
            del state

        segment_start = time.time()

        def elapsed() -> float:
            return elapsed_before + time.time() - segment_start

        def ordered_es_meta() -> list[dict]:
            seen: set[str] = set()
            items: list[dict] = []
            for _frac, tag in es_fracs:
                if tag in es_dumps_meta and tag not in seen:
                    items.append(es_dumps_meta[tag])
                    seen.add(tag)
            for tag, item in sorted(es_dumps_meta.items()):
                if tag not in seen:
                    items.append(item)
            return items

        def _maybe_dump_es_fracs(steps_done: int) -> None:
            if es_spec is None or steps_done not in es_schedule:
                return
            pending = [(frac, tag) for frac, tag in es_schedule[steps_done] if tag not in es_dumped]
            if not pending:
                return
            was_training = model.training
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            np_rng = np.random.get_state()
            try:
                es_full = predict(model, val, feed_ids=es_spec["fidx"])
            finally:
                np.random.set_state(np_rng)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                model.train(was_training)
            es_scores = np.ascontiguousarray(es_full[es_spec["rows"]], dtype=np.float32)
            es_ndcg = ndcg(es_scores, es_spec["targets"], es_spec["sub_offsets"], es_spec["sizes"])
            es_ndcg10 = _ndcg_at_k(es_scores, es_spec["targets"], es_spec["sub_offsets"], es_spec["sizes"], k=10)
            for frac, tag in pending:
                fname = f"es_frac_{tag}_{args.member}.npy"
                local_file = local_es_dir / fname
                drive_file = drive_es_dir / fname
                atomic_save_npy(local_file, es_scores)
                atomic_copy(local_file, drive_file)
                es_dumped.add(tag)
                es_dumps_meta[tag] = {
                    "frac": float(frac),
                    "tag": tag,
                    "step": int(steps_done),
                    "total_steps": int(total),
                    "file": f"es_fracs/{fname}",
                    "sha256": sha256(drive_file),
                    "n_feeds": es_spec["n_feeds"],
                    "n_candidates": es_spec["n_candidates"],
                    "es_feeds_canonical_sha256": es_spec["canonical_sha256"],
                    "es_ndcg": float(es_ndcg),
                    "es_ndcg_at10": float(es_ndcg10),
                }
                log(f"[fedos] es_frac step {steps_done}/{total} ({frac:g}): "
                    f"es_ndcg {es_ndcg:.5f} es_ndcg@10 {es_ndcg10:.5f} rows {len(es_scores)} -> {fname}")
            meta_payload = json.dumps({"member": args.member, "dumps": ordered_es_meta()}, indent=1)
            atomic_write_text(local_es_dir / "es_fracs_meta.json", meta_payload)
            atomic_write_text(drive_es_dir / "es_fracs_meta.json", meta_payload)

        def save_state(steps_done: int) -> None:
            saved_state = {
                "version": STATE_VERSION, "settings": settings, "fingerprint": fingerprint,
                "step": steps_done, "total": total,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizers": [o.state_dict() for o in run.optimizers],
                "explorer": {"rng": explorer.rng.bit_generator.state, "plan": explorer.plan,
                             "position": explorer.position, "used": explorer.used},
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "best_score": best_score,
                "best_state": None if best_state is None else {k: v.detach().cpu() for k, v in best_state.items()},
                "kept_step": kept_step, "loss_sum": loss_sum, "loss_n": loss_n,
                "elapsed": elapsed(), "timing": timing,
                "es_dumped": sorted(es_dumped), "es_dumps_meta": dict(es_dumps_meta),
            }
            fm_gen = getattr(run, "fm_generator", None)
            if fm_gen is not None:
                saved_state["fm_rng"] = fm_gen.get_state()
            store.save(saved_state)
            atomic_copy(files.log, drive_log)

        model.train()
        last_save = time.time()
        steps_this_start = 0
        batch = loss = None
        for step in range(start_step, total):
            step_started = time.time()
            batch_feeds = run.plan.plan[step]
            set_learning_rate(run.optimizers, schedule.learning_rate(step))
            if schedule.in_cooldown(step) and explorer.replaces():
                batch_feeds = explorer.next()
            batch = train.gather(batch_feeds, with_positions=True)
            weight = schedule_position_weight(schedule, step, total, recipe)
            rdrop_fn = getattr(T, "rdrop_active", None)
            use_rdrop = bool(rdrop_fn(step, total, recipe)) if callable(rdrop_fn) else False
            online_teacher = getattr(run, "online_teacher", None)
            fm_generator = getattr(run, "fm_generator", None)
            if online_teacher is not None:
                loss = T.training_loss(model, batch, recipe, run.teacher, run.exploration, weight,
                                       online_teacher=online_teacher, fm_generator=fm_generator)
            elif use_rdrop:
                loss = T.training_loss(model, batch, recipe, run.teacher, run.exploration, weight,
                                       use_rdrop=True)
            else:
                loss = T.training_loss(model, batch, recipe, run.teacher, run.exploration, weight)
            loss_val = _check_step_loss_health(loss, step)
            for optimizer in run.optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.GRADIENT_CLIP)
            for optimizer in run.optimizers:
                optimizer.step()
            if step % T.LOSS_SAMPLE_EVERY == 0:
                loss_sum, loss_n = loss_sum + loss_val, loss_n + 1
            steps_this_start += 1
            if steps_this_start > TIMING_SKIP_STEPS:
                timing["step_seconds"] += time.time() - step_started
                timing["timed_steps"] += 1

            if (step + 1) % recipe.eval_every == 0 or step == total - 1:
                eval_started = time.time()
                val_score = float("nan") if args.skip_val_evals else T.validation_ndcg(model, val)[1]
                held = T.holdout_ndcg(model, train, holdout, run.holdout_rows) if holdout is not None else float("nan")
                mean_loss = loss_sum / loss_n if loss_n else float("nan")
                log(f"step {step + 1}/{total} loss {mean_loss:.4f} val_ndcg {val_score:.5f} "
                    f"holdout_ndcg {held:.5f} lr {schedule.learning_rate(step):.2e} "
                    f"{elapsed() / 60:.1f} min, exploration batches so far {explorer.used}")
                ssmax_line = _format_ssmax_log(model)
                if ssmax_line is not None:
                    log(f"step {step + 1}/{total} {ssmax_line}")
                loss_sum, loss_n = 0.0, 0
                if holdout is not None and step + 1 >= recipe.select_from_step and held > best_score:
                    best_score, best_state, kept_step = held, copy.deepcopy(model.state_dict()), step + 1
                timing["eval_seconds"] += time.time() - eval_started
                timing["evals"] += 1

            if (step + 1) % args.progress_every == 0 and timing["timed_steps"]:
                per_step = timing["step_seconds"] / timing["timed_steps"]
                left = (total - step - 1) * per_step / 3600
                print(f"[fedos] {args.member}: step {step + 1}/{total}, {per_step:.3f} s/step, "
                      f"about {left:.2f} h left", flush=True)

            _maybe_dump_es_fracs(step + 1)

            final = step == total - 1
            pause = (_stop_requested or (args.stop_after_steps and steps_this_start >= args.stop_after_steps)) \
                and not final
            due = time.time() - last_save >= args.ckpt_minutes * 60 or \
                (args.ckpt_steps and (step + 1) % args.ckpt_steps == 0)
            if final or pause or due:
                save_state(step + 1)
                last_save = time.time()
                log(f"[fedos] state saved at step {step + 1}/{total} -> {store.drive}")
            if pause:
                log(f"[fedos] paused at step {step + 1}/{total}; run the same command again to continue")
                return EXIT_PAUSED

        train_minutes = round(elapsed() / 60, 1)
        if best_state is not None:
            model.load_state_dict(best_state)
        val_scores, val_score = T.validation_ndcg(model, val)
        summary = dict(kept_step=kept_step, total_steps=total, train_minutes=train_minutes, val_ndcg=val_score,
                       holdout_ndcg=None if holdout is None else best_score)
        if es_dumps_meta:
            summary["es_fracs"] = ordered_es_meta()
        run = train = val = explorer = best_state = batch = loss = None   # free the train split on the GPU
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for stale in (files.checkpoint, *files.predictions.values()):
            stale.unlink(missing_ok=True)   # local leftovers of an earlier attempt; Drive holds the truth
        files.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(files.checkpoint, model, name=args.member, seed=args.seed, recipe=recipe.settings(), **summary)
        save_scores(files.predictions["val"], val_scores)
        log(f"kept step {summary['kept_step']} val_ndcg {summary['val_ndcg']:.5f}; "
            f"train time {summary['train_minutes']} min")
        test = load_split("test", recipe.model.view, device)
        save_scores(files.predictions["test"], predict(model, test))
        log(f"saved {files.checkpoint.name} and the val and test predictions")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0

    outputs = {}
    for local in (files.checkpoint, *files.predictions.values()):
        target = drive_dir / local.parent.name / local.name
        atomic_copy(local, target)
        outputs[f"{local.parent.name}/{local.name}"] = sha256(local)
    if es_dumps_meta:
        meta_items = ordered_es_meta()
        meta_payload = json.dumps({"member": args.member, "dumps": meta_items}, indent=1)
        drive_meta = drive_es_dir / "es_fracs_meta.json"
        atomic_write_text(drive_meta, meta_payload)
        outputs["es_fracs/es_fracs_meta.json"] = sha256(drive_meta)
        for item in meta_items:
            rel = item["file"]
            fname = Path(rel).name
            drive_es_file = drive_es_dir / fname
            local_es_file = local_es_dir / fname
            if not drive_es_file.exists():
                if not local_es_file.exists():
                    raise FileNotFoundError(f"Missing ES fraction dump {drive_es_file} (and local {local_es_file})")
                atomic_copy(local_es_file, drive_es_file)
            outputs[rel] = sha256(drive_es_file)
    atomic_copy(files.log, drive_log)
    per_step = timing["step_seconds"] / timing["timed_steps"] if timing["timed_steps"] else None
    per_eval = timing["eval_seconds"] / timing["evals"] if timing["evals"] else None
    report = {"member": args.member, "seed": args.seed, "recipe": recipe.settings(), "summary": summary,
              "sec_per_step": per_step, "sec_per_eval": per_eval, "peak_gpu_gib": round(peak, 2),
              "files": outputs, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.project_recipe is not None:
        production = T.TrainingRecipe.read(args.project_recipe)
        report["projection"] = {"recipe": str(args.project_recipe), "total_steps": T.run_length(production),
                                "eval_every": production.eval_every}
    atomic_write_text(done_file, json.dumps(report, indent=1, default=str))
    log(f"[fedos] {args.member}: done, outputs and done.json in {drive_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
