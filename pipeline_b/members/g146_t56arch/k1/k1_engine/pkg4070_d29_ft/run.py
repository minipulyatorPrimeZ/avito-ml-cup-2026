"""D29 K1s3 on the existing val/test release. Launch with the Windows CUDA Python."""
from __future__ import annotations

import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / "native"))
for name in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import contextlib
import gc
import json
import shutil
import time
import traceback
import zipfile

import numpy as np
import polars as pl
import psutil
import torch

import activation_runtime
import model as t3
from pack_inputs import BASELINE_SHA, DENSE, FOLDS_SHA, KEYS, LASTVAL_SHA, Z_BASE, Z_REL, checked, sha
import runtime
from src import data, nn_hist as nh

ARMS = ("K", "Z", "H")
GIB = 2**30
RAM_RESERVE = 5 * GIB // 2
RAM_WAIT_SECONDS = 600
RAM_POLL_SECONDS = 20
PREDICT_RAM_PER_FEED = 4 * 2**20
MIN_PREDICT_BATCH = 8
REFERENCE = 0.390105854854

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
nh.H = 256
nh.WORKERS = 1
activation_runtime.install(t3)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def package_digests():
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in
            (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines())}


def require_ram(extra=0):
    required = RAM_RESERVE + extra
    available = psutil.virtual_memory().available
    if available >= required:
        return
    deadline = time.monotonic() + RAM_WAIT_SECONDS
    gc.collect()
    while (available := psutil.virtual_memory().available) < required:
        remaining = deadline - time.monotonic()
        message = (f"RAM available {available / GIB:.2f} GiB; need {required / GIB:.2f} GiB "
                   f"including {RAM_RESERVE / GIB:g} GiB reserve")
        if remaining <= 0:
            raise RuntimeError(f"{message} after {RAM_WAIT_SECONDS}s")
        print(f"{message}; retry in {min(RAM_POLL_SECONDS, remaining):.0f}s", flush=True)
        time.sleep(min(RAM_POLL_SECONDS, remaining))
    print(f"RAM recovered: {available / GIB:.2f} GiB available", flush=True)


def release_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def guard_training_ram():
    native_batches = nh.batches

    def batches(*args, **kwargs):
        for index, batch in enumerate(native_batches(*args, **kwargs)):
            if index % 8 == 0:
                require_ram()
            yield batch

    nh.batches = batches


def prepare_input(source, out, digests):
    manifest_sha = digests["MANIFEST.json"]
    if source.is_dir():
        root = source
    else:
        checked(source, digests["gleb-pkg4070-d29-ft.zip"])
        root = out / "inputs"
        with zipfile.ZipFile(source) as archive:
            manifest_bytes = archive.read("MANIFEST.json")
            members = ["MANIFEST.json", *json.loads(manifest_bytes)["files"]]
            if sorted(members) != sorted(archive.namelist()):
                raise ValueError("Input ZIP members differ from manifest")
            marker = root / "MANIFEST.json"
            if not marker.is_file() or sha(marker) != manifest_sha:
                # Commit the manifest only after each listed member has been extracted.
                required = sum(entry.file_size for entry in archive.infolist())
                if shutil.disk_usage(out).free < required + GIB:
                    raise RuntimeError("Need room for input extraction and predictions")
                for member in members[1:]:
                    archive.extract(member, root)
                temporary = marker.with_suffix(".tmp")
                temporary.write_bytes(manifest_bytes)
                temporary.replace(marker)
    manifest_file = checked(root / "MANIFEST.json", manifest_sha)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        checked(root / name, digest)
    return root, manifest


def choose_data_root(explicit):
    if explicit is not None:
        return explicit.resolve()
    candidates = []
    if os.environ.get("AVITO_DATA_DIR"):
        candidates.append(Path(os.environ["AVITO_DATA_DIR"]))
    if os.environ.get("GPUHUB_DATA_S26_FULL_VAL_20261112"):
        candidates.append(Path(os.environ["GPUHUB_DATA_S26_FULL_VAL_20261112"]).parent)
    candidates += [Path(os.environ.get("AVITO_DATA", "data")), Path.cwd() / "competition"]
    for candidate in candidates:
        if all((candidate / s / "item_embeddings/data.meta").is_file() for s in ("val", "test")):
            return candidate.resolve()
    raise FileNotFoundError("Pass --data-root for the folder containing val/ and test/")


def verify_raw(root, manifest):
    for entry in manifest["raw"]:
        path = root / entry["path"]
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Release raw part size differs: {path.name}")
        checked(path, entry["sha256"])
    for split, entry in manifest["embeddings"].items():
        root_split = root / split
        files = data.part_files(root_split)
        if len(files) != manifest["splits"][split]["parts"]:
            raise ValueError(f"Unexpected raw part count in {split}")
        directory = root_split / "item_embeddings"
        checked(directory / "data.meta", entry["meta_sha256"])
        if (directory / "data.memmap").stat().st_size != entry["size"]:
            raise ValueError(f"Embedding size differs in {split}")


def release_inputs(inputs, root, weights, count):
    folds_file = checked(inputs / "split_manifest_val_a2.parquet", FOLDS_SHA)
    mask_file = checked(inputs / "lastval_mask.parquet", LASTVAL_SHA)
    folds = pl.read_parquet(folds_file).sort("feed_id")
    mask = pl.read_parquet(mask_file).sort("feed_id")
    if not folds.select("feed_id", "es_release").equals(mask.select("feed_id", "es_release")):
        raise ValueError("Release ES masks disagree")
    if weights["a2_manifest_sha256"] != FOLDS_SHA:
        raise ValueError("Checkpoint release fold SHA differs")
    raw = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"])
                    for p in data.part_files(root / "val")]).sort("feed_id")
    if not raw.equals(folds.select("feed_id", "user_id")):
        raise ValueError("Release val feed/user keys differ")
    if folds["feed_id"].n_unique() != len(folds) or folds.null_count().row(0) != (0,) * folds.width:
        raise ValueError("Invalid fold manifest")
    for fold in range(5):
        outer = folds["fold"] == fold
        if not outer.any() or np.intersect1d(folds["group_key"].filter(outer),
                                            folds["group_key"].filter(~outer)).size:
            raise ValueError(f"Missing fold or user leakage: outer fold {fold}")
    local = nh.val_split(raw)["_es"]
    print(f"Frozen ES mask matched {len(folds)} release feeds; "
          f"local Polars hash differences (unused)={int((local != folds['es_release']).sum())}", flush=True)
    folds = folds.with_columns(mask["is_lastval"])
    if count:
        ids = pl.read_parquet(data.part_files(root / "val")[0], columns=["feed_id"]).sort("feed_id").head(count)["feed_id"]
        if len(ids) != count:
            raise ValueError(f"Expected {count} feeds in the first val shard")
        folds = folds.filter(pl.col("feed_id").is_in(ids.implode()))
    return folds


def load_table(arm, split, inputs, root, smoke_ids=None):
    paths = data.part_files(root / split)
    if smoke_ids is not None:
        paths = paths[:1]
    parts = []
    for path in paths:
        part = pl.read_parquet(inputs / "cache" / split / "v1" / path.name)
        if smoke_ids is not None:
            part = part.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
        part = part.sort(*KEYS[:2])
        part = data.add_relative(part, data.REL_COLS + data.V1_REL_COLS)
        if arm != "K":
            replace = (*Z_BASE, *Z_REL) if arm == "Z" else (DENSE,)
            side = pl.read_parquet(inputs / "columns" / split / path.name, columns=[*KEYS, *replace])
            if smoke_ids is not None:
                side = side.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
            if not part.select(KEYS).equals(side.select(KEYS).cast(part.select(KEYS).schema)):
                raise ValueError(f"Column sidecar misaligned for {arm}/{split}/{path.name}")
            if arm == "Z":
                part = part.with_columns(side[c].alias(c) for c in replace)
            else:
                part = part.with_columns(side[DENSE].alias("ih_tr_n"))
        parts.append(part)
        require_ram()
    return pl.concat(parts, how="vertical_relaxed")

def read_raw(root, split, smoke_ids=None):
    columns = ["feed_id", "item_id", "item_id__embedding_idx", "history__item_id__embedding_idx",
               "history__category_id", "history__event_type", "history__event_source", "user_embedding"]
    paths = data.part_files(root / split)
    if smoke_ids is not None:
        return pl.read_parquet(paths[0], columns=columns).filter(pl.col("feed_id").is_in(smoke_ids.implode()))
    return pl.concat([pl.read_parquet(path, columns=columns) for path in paths], how="vertical_relaxed")


def feed_data(arm, split, inputs, root, feats, smoke_ids=None):
    cfg = dict(data_dir=str(root), cache_dir=str(inputs / "cache"))
    raw = read_raw(root, split, smoke_ids)
    cache = load_table(arm, split, inputs, root, smoke_ids)
    require_ram()
    ds = nh.FeedData(split, cfg, common=True, raw=raw, cache=cache)
    if ds.feats != feats:
        raise ValueError(f"Unexpected feature order in {arm}/{split}")
    return ds


def normalization_stats(val, ids):
    rows = nh.row_indices(val, ids)
    mean = np.empty(len(val.feats), np.float64)
    std = np.empty_like(mean)
    for start in range(0, len(mean), 16):
        columns = slice(start, start + 16)
        values = val.x[rows, columns].astype(np.float64)
        values[~np.isfinite(values)] = np.nan
        mean[columns] = np.nanmean(values, axis=0)
        std[columns] = np.nanstd(values, axis=0)
    mean = np.nan_to_num(mean, nan=0, posinf=0, neginf=0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1).astype(np.float32)
    return mean, std


def fit_normalization(val, ids, saved):
    mean, std = normalization_stats(val, ids)
    norm = saved["a2_normalization"]
    take = np.asarray(norm["v0_mask"], bool)
    mean[take] = np.asarray(norm["mean"], np.float32)[take]
    std[take] = np.asarray(norm["std"], np.float32)[take]
    return mean, std


def new_model(saved, recipe, device, fold):
    torch.manual_seed(recipe["nn_finetune_seed"] * 100 + fold)
    network = t3.make_model(len(saved["features"]), True, recipe).to(device)
    network.load_state_dict(saved["ema"], strict=True)
    network.zero_tabular()
    return network


def predict_batches(ds, order, mean, std, batch, device, score):
    # Stream one batch at a time, without the training loader's prefetch.
    limit = batch
    for begin in range(0, len(order), batch):
        bucket = order[begin:begin + batch]
        # Keep the unsplit bucket's candidate padding, including in attention.
        width = int(ds.lens[bucket[-1]])
        start = 0
        while start < len(bucket):
            remaining = len(bucket) - start
            available = psutil.virtual_memory().available
            previous = limit
            while (limit > MIN_PREDICT_BATCH and min(limit, remaining) > MIN_PREDICT_BATCH
                   and available < RAM_RESERVE + min(limit, remaining) * PREDICT_RAM_PER_FEED):
                limit = max(MIN_PREDICT_BATCH, limit // 2)
            if limit != previous:
                print(f"Predict RAM {available / GIB:.2f} GiB: batch {previous} -> {limit}", flush=True)
            chunks = (remaining + limit - 1) // limit
            count = (remaining + chunks - 1) // chunks
            require_ram(count * PREDICT_RAM_PER_FEED)
            current = bucket[start:start + count]
            try:
                args = ds.batch(current, mean, std, candidate_width=width)
                scores = score([tensor.to(device) for tensor in args])
            except (MemoryError, torch.cuda.OutOfMemoryError):
                if count <= MIN_PREDICT_BATCH:
                    raise
            except RuntimeError as error:
                if count <= MIN_PREDICT_BATCH or "DefaultCPUAllocator: can't allocate memory" not in str(error):
                    raise
            else:
                del args
                yield current, scores
                del scores
                start += count
                continue
            # Drop the failed batch before retrying the same feeds.
            args = None
            limit = max(MIN_PREDICT_BATCH, count // 2)
            print(f"Predict allocation failed: batch {count} -> {limit}", flush=True)
            release_memory(device)


def predict_fp32(network, ds, ids, mean, std, batch, device):
    old_amp = runtime.AMP
    old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    runtime.AMP = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return runtime.predict(network.float(), ds, ids, mean, std, batch, device, predict_batches)
    finally:
        runtime.AMP = old_amp
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def train_accumulated(network, val, ids, mean, std, device, opt, clip, *, effective=128, micro=64):
    """Keep one Adam step per length bucket while streaming smaller batches."""
    if not hasattr(opt, "t_batch_rng"):
        opt.t_batch_rng = np.random.default_rng(torch.initial_seed())
    ordered = runtime.ft_order_ids(val, ids, effective, opt.t_batch_rng)
    val._prep()
    has_click = np.add.reduceat(val.y_flat, val.offset[:-1]) > 0
    network.train()
    for start in range(0, len(ordered), effective):
        ids = ordered[start:start + effective]
        num_pos = max(1, int(has_click[ids].sum()))
        num_items = int(val.lens[ids].sum())
        opt.zero_grad(set_to_none=True)
        for _, args in nh.batches(val, ids, mean, std, micro, device):
            mask, y = args[3:5]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=runtime.AMP):
                scores = network(*args).float()
                logprob = scores.masked_fill(~mask, -1e9).log_softmax(1)
                rank = (-(y * logprob).sum(1) / y.sum(1).clamp(min=1)).sum() / num_pos
                bce = torch.nn.functional.binary_cross_entropy_with_logits(scores[mask], y[mask], reduction="sum")
                loss = rank + .3 * bce / num_items
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite accumulated loss")
            loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(network.parameters(), clip)):
            raise ValueError("Nonfinite accumulated gradients")
        opt.step()


def fold_indices(folds, fold):
    outer = folds["fold"].to_numpy() == fold
    inner = folds[f"inner_es_{fold}"].to_numpy()
    return tuple(np.flatnonzero(mask) for mask in (~outer & ~inner, ~outer & inner, outer))


def fit_fold(val, ids, mean, std, saved, recipe, device, fold, batch, checkpoint, *,
             network=None, train_epoch=None, epoch_callback=None):
    fitids, esids, _ = ids
    if any(len(part) == 0 for part in ids):
        raise ValueError(f"Empty split in release fold {fold}")
    if network is None:
        network = new_model(saved, recipe, device, fold)
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network.load_state_dict(state, strict=True)
        print(f"fold {fold+1}: using completed fold", flush=True)
        return network
    opt = torch.optim.Adam(network.parameters(), lr=recipe["nn_finetune_lr"])
    rng = np.random.default_rng(recipe["nn_finetune_seed"] * 100 + fold)
    best, beststate = -1., None
    esrows = nh.row_indices(val, esids)
    feed_ids = val.frame["feed_id"].to_numpy()[esrows]
    target = val.frame["target"].to_numpy()[esrows]
    for epoch in range(recipe["nn_epochs"]):
        started = time.monotonic()
        require_ram()
        order = rng.permutation(fitids)
        if train_epoch is not None:
            train_epoch(network, val, order, mean, std, batch, device, opt, recipe["nn_grad_clip"])
        elif batch == 128:
            runtime.train_epoch(network, val, order, mean, std, batch, device, opt,
                                grad_clip=recipe["nn_grad_clip"])
        else:
            train_accumulated(network, val, order, mean, std, device, opt, recipe["nn_grad_clip"])
        predictions = predict_fp32(network, val, esids, mean, std, batch, device)
        _, per_feed = nh.metric.ndcg_per_feed(feed_ids, target, predictions)
        score = float(per_feed.mean())
        if not np.isfinite(score):
            raise ValueError("Nonfinite inner fold NDCG")
        if score > best:
            best, beststate = score, {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
        print(f"fold {fold+1} epoch {epoch+1} inner_ndcg={score:.8f} "
              f"seconds={time.monotonic()-started:.1f}", flush=True)
        if epoch_callback is not None:
            epoch_callback(epoch + 1, score, network)
    runtime.save(checkpoint, beststate)
    network.load_state_dict(beststate, strict=True)
    return network


def write_parquet(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def score_eval(frame, folds):
    eval_mask = folds.filter(pl.col("is_lastval") & ~pl.col("es_release")).select("feed_id", "group_key")
    frame = frame.filter(~pl.col("_es")).join(eval_mask, on="feed_id", validate="m:1")
    ids, scores = nh.metric.ndcg_per_feed(frame["feed_id"], frame["target"], frame["score"])
    if len(ids) != len(eval_mask) or not np.array_equal(ids, eval_mask["feed_id"].to_numpy()):
        raise ValueError("Missing LASTVAL EVAL predictions")
    return scores, eval_mask["group_key"].to_numpy()


def paired_interval(scores, control, groups):
    delta = scores - control
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(7)
    samples = np.empty(5000)
    for start in range(0, len(samples), 50):
        draw = rng.integers(len(counts), size=(50, len(counts)))
        samples[start:start+50] = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    return {"delta": float(delta.mean()), "lower95": float(low), "upper95": float(high)}


def run_arm(arm, inputs, root, out, folds, saved, recipe, device, batch):
    started = time.monotonic()
    print(f"{arm}: batch={batch}, Adam lr={recipe['nn_finetune_lr']}, "
          f"epoch count={recipe['nn_epochs']}", flush=True)
    feats = saved["features"]
    val = feed_data(arm, "val", inputs, root, feats)
    indexed = val.frame.select("feed_id").unique(maintain_order=True)
    if not indexed["feed_id"].equals(folds["feed_id"]):
        raise ValueError("Val feed order differs from the release manifest")
    oof = np.full(len(val.frame), np.nan, dtype=np.float32)
    models = []
    for fold in range(5):
        ids = fold_indices(folds, fold)
        fitids, _, outerids = ids
        mean, std = fit_normalization(val, fitids, saved)
        checkpoint = out / "folds" / f"fold_{fold + 1}.pt"
        network = fit_fold(val, ids, mean, std, saved, recipe, device, fold, batch, checkpoint)
        oof[nh.row_indices(val, outerids)] = predict_fp32(network, val, outerids, mean, std, batch, device)
        models.append((network.cpu(), mean, std))
        release_memory(device)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF val")
    val_pred = val.frame.with_columns(
        pl.Series("score", oof), pl.Series("_es", np.repeat(folds["es_release"].to_numpy(), val.lens)),
    ).select("feed_id", "item_id", "score", "target", "_es")
    scores, groups = score_eval(val_pred, folds)
    write_parquet(val_pred, out / "val_pred.parquet")
    del val, val_pred, oof
    release_memory(device)
    test = feed_data(arm, "test", inputs, root, feats)
    ids = np.arange(len(test.lens))
    pred = np.zeros(len(test.frame), np.float32)
    for network, mean, std in models:
        pred += predict_fp32(network.to(device), test, ids, mean, std, batch, device) / len(models)
        network.cpu()
        release_memory(device)
    if not np.isfinite(pred).all():
        raise ValueError("Incomplete test predictions")
    test_pred = test.frame.with_columns(pl.Series("score", pred)).select("feed_id", "item_id", "score", "f1")
    write_parquet(test_pred, out / "test_pred.parquet")
    result = dict(arm=arm, batch=batch, LASTVAL_EVAL=float(scores.mean()), eval_feeds=len(scores),
                  seconds=round(time.monotonic()-started, 1),
                  peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                  output_sha256={name: sha(out / name) for name in ("val_pred.parquet", "test_pred.parquet")})
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)
    return result, scores, groups


class Log:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, value):
        self.log.write(value)
        self.stream.write(value)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def attempt(inputs, data_root, out, folds, saved, recipe, device, batch):
    control = None
    results = {}
    for arm in ARMS:
        folder = out / arm
        folder.mkdir(parents=True, exist_ok=True)
        release_memory(device)
        torch.cuda.reset_peak_memory_stats()
        with (folder / "run.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(Log(sys.stdout, log)), contextlib.redirect_stderr(Log(sys.stderr, log)):
                try:
                    result, scores, groups = run_arm(arm, inputs, data_root, folder, folds, saved, recipe, device, batch)
                except Exception:
                    traceback.print_exc()
                    raise
        if arm == "K":
            control = scores
        else:
            result["vs_K"] = paired_interval(scores, control, groups)
        results[arm] = result
    k_pass = abs(results["K"]["LASTVAL_EVAL"] - REFERENCE) <= .0003
    summary = {"K_reference": REFERENCE, "K_tolerance": .0003, "K_passed": k_pass,
               "EVAL_previously_examined": True, "batch": batch, "accumulation": 128 // batch, "arms": results}
    write_json(out / "RESULT.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not k_pass:
        print("K outside tolerance. Return the outputs and logs for diagnosis.", flush=True)


def dry_run(inputs, root, out, folds, saved, recipe, batch):
    device = torch.device("cpu")
    runtime.AMP = False
    smoke_ids = folds["feed_id"]
    fitids, _, _ = fold_indices(folds, 0)
    features = saved["features"]
    cfg = dict(data_dir=str(root), cache_dir=str(inputs / "cache"))
    native_table = data.load_cached("val", n_files=1, cfg=cfg, version="v1")
    native_table = native_table.filter(pl.col("feed_id").is_in(smoke_ids.implode()))
    native_val = nh.FeedData("val", cfg, raw=read_raw(root, "val", smoke_ids), cache=native_table, common=True)
    native_mean, native_std = fit_normalization(native_val, fitids, saved)
    torch.manual_seed(300)
    native_model = t3.make_model(len(features), True, recipe)
    native_model.load_state_dict(saved["ema"], strict=True)
    native_model.zero_tabular()
    ids = np.arange(len(smoke_ids))
    reference = runtime.predict(native_model, native_val, ids, native_mean, native_std, 16, device)
    report = {"feeds": len(ids), "arms": {}}
    for arm in ARMS:
        val = feed_data(arm, "val", inputs, root, features, smoke_ids)
        mean, std = fit_normalization(val, fitids, saved)
        model = new_model(saved, recipe, device, 0)
        predictions = predict_fp32(model, val, ids, mean, std, 16, device)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Nonfinite smoke prediction for {arm}")
        delta = float(np.abs(predictions - reference).max())
        if arm == "K":
            for a, b in zip(val.batch(ids[:16], mean, std), native_val.batch(ids[:16], native_mean, native_std)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            np.testing.assert_array_equal(predictions, reference)
        test_ids = pl.read_parquet(data.part_files(root / "test")[0], columns=["feed_id"]).head(16)["feed_id"]
        test = feed_data(arm, "test", inputs, root, features, test_ids)
        test_pred = predict_fp32(model, test, np.arange(len(test_ids)), mean, std, 16, device)
        if not np.isfinite(test_pred).all():
            raise ValueError(f"Nonfinite test prediction for {arm}")
        opt = torch.optim.Adam(model.parameters(), lr=recipe["nn_finetune_lr"])
        previous = next(model.parameters()).detach().clone()
        if batch == 128:
            runtime.STEPS_LIMIT = 1
            runtime.train_epoch(model, val, fitids[:16], mean, std, 16, device, opt,
                                grad_clip=recipe["nn_grad_clip"])
        else:
            train_accumulated(model, val, fitids[:128], mean, std, device, opt, recipe["nn_grad_clip"])
        if torch.equal(previous, next(model.parameters())):
            raise ValueError(f"Adam update did not change weights for {arm}")
        inputs_changed = int(np.count_nonzero(~((val.x == native_val.x) |
                                              (np.isnan(val.x) & np.isnan(native_val.x)))))
        if (arm == "K") != (inputs_changed == 0):
            raise ValueError(f"Unexpected feature change count for {arm}: {inputs_changed}")
        report["arms"][arm] = {"val_rows": len(predictions), "test_rows": len(test_pred),
                                "changed_input_values": inputs_changed,
                                "max_abs_logit_delta_from_native": delta, "adam_step": True}
        print(f"DRY {arm}: {report['arms'][arm]}", flush=True)
    report["cuda_initialized"] = torch.cuda.is_initialized()
    write_json(out / "DRY_RUN.json", report)


@contextlib.contextmanager
def run_lock(out):
    with (out / ".run.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(args, out):
    digests = package_digests()
    for name, digest in digests.items():
        if name not in ("MANIFEST.json", "gleb-pkg4070-d29-ft.zip"):
            checked(PACKAGE / name, digest)
    require_ram()
    inputs, manifest = prepare_input(args.input.resolve(), out, digests)
    data_root = choose_data_root(args.data_root)
    verify_raw(data_root, manifest)
    recipe_path = PACKAGE / "k1s3.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    saved = torch.load(checked(inputs / "D29_epoch12.pt", BASELINE_SHA), map_location="cpu", weights_only=False)
    if (saved["a2_arm"] != "P0" or list(saved["files"]) != list(range(512))
            or len(saved["features"]) != 104 or saved["nn_options"] != nh.nn_options(recipe)
            or saved["a2_normalization"]["features"] != saved["features"]):
        raise ValueError("D29 EMA checkpoint and frozen K1s3 recipe differ")
    folds = release_inputs(inputs, data_root, saved, args.dry_run)
    if args.preflight_only:
        print("PREFLIGHT OK", flush=True)
        return
    if args.dry_run:
        dry_run(inputs, data_root, out, folds, saved, recipe, args.batch)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Run with the existing CUDA/BF16-enabled Python")
    signature_path = out / "RUN_INPUTS.json"
    signature = {"data_root": str(data_root), "package": sha(PACKAGE / "SHA256SUMS"),
                 "manifest": digests["MANIFEST.json"]}
    if signature_path.exists() and json.loads(signature_path.read_text(encoding="utf-8")) != signature:
        raise ValueError("Run inputs changed; pass a fresh --out")
    write_json(signature_path, signature)
    torch.cuda.init()
    guard_training_ram()
    device = torch.device("cuda")
    runtime.AMP = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    fallback_marker = out / "BATCH128_OOM.json"
    if args.batch == 128 and not fallback_marker.exists():
        try:
            attempt(inputs, data_root, out / "batch128", folds, saved, recipe, device, 128)
            return
        except torch.OutOfMemoryError as error:
            write_json(fallback_marker, {"error": str(error)})
            print("CUDA OOM: restarting all three arms with 64 feeds x 2", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    attempt(inputs, data_root, out / "batch64x2", folds, saved, recipe, device, 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("gleb-pkg4070-d29-ft.zip"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("pkg4070_d29_ft_out"))
    parser.add_argument("--batch", type=int, choices=[64, 128], default=128)
    parser.add_argument("--dry-run", type=int, choices=[200],
                        help="CPU only, 200 val feeds, test sample and first update")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        execute(args, out)

if __name__ == "__main__":
    main()
