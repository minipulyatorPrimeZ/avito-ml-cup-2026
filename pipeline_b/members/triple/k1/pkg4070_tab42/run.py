"""Use the TAB53n input package and gate K1s3 on one released K1s7 fold."""
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

for name in ("POLARS_MAX_THREADS", "POLARS_ASYNC_THREAD_COUNT", "RAYON_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pkg4070_k1 import run as k1

np, pl, torch = k1.np, k1.pl, k1.torch
baseline = k1.baseline
nh = k1.nh
GIB = k1.GIB
PARITY_LIMIT = 0.0003
FOLD = 0
SOURCE = "fffccc6c9ed1c2d145523d7b2e70a76722f3ff2721afb67453bf8625eba92c05"
KEYS = ["feed_id", "item_id"]
RAW = ("feed_id", "item_id", "item_id__embedding_idx", "history__item_id__embedding_idx",
       "history__category_id", "history__event_type", "history__event_source", "user_embedding")


def track_memory(max_gib=3):
    process = k1.psutil.Process()
    original = baseline.require_ram
    peak = 0

    def check(extra=0):
        nonlocal peak
        info = process.memory_info()
        peak = max(peak, info.rss, getattr(info, "peak_wset", 0))
        if peak > max_gib * GIB:
            raise MemoryError(f"Process RSS {peak / GIB:.3f} GiB exceeded {max_gib:g} GiB")
        original(extra)
        return peak

    baseline.require_ram = k1.require_ram = check
    return check


def read_raw(root, split, smoke_ids=None):
    if smoke_ids is not None:
        return baseline.read_raw(root, split, smoke_ids)
    # FeedData only consumes the first H entries. Trim each shard before
    # concatenating so discarded histories never accumulate in RAM.
    head = [pl.col(column).list.head(nh.H) for column in RAW if column.startswith("history__")]
    return pl.concat([pl.read_parquet(path, columns=RAW).with_columns(head)
                      for path in k1.data.part_files(root / split)], how="vertical_relaxed")


class Feeds(nh.FeedData):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prep()
        del self.raw

    def batch(self, ids, mean, std, *, candidate_width=None):
        tensors = super().batch(ids, mean, std, candidate_width=candidate_width)
        k1.require_ram()
        return tensors


def sequential_batches(ds, ids, mean, std, batch, device):
    for start in range(0, len(ids), batch):
        current = ids[start:start + batch]
        yield current, [tensor.to(device) for tensor in ds.batch(current, mean, std)]


def load_dataset(*args, **kwargs):
    return k1.feed_dataset(*args, **kwargs, dataset_type=Feeds, stream_features=True)


def parity(inputs, root, out, cohort, saved, recipe, folds, device):
    val = load_dataset(inputs, root, "val", saved, "K")
    if not val.frame["feed_id"].unique(maintain_order=True).equals(folds["feed_id"]):
        raise ValueError("Val feed order differs from the frozen release")
    ids = k1.fold_indices(folds, FOLD)
    mean, std = k1.normalize(val, ids[0], saved, "K")
    network = k1.fit_fold(val, ids, mean, std, saved, recipe, device, FOLD, 128,
                          out / cohort["name"] / "folds" / "fold_1.pt")
    heldout = val.frame[nh.row_indices(val, ids[2])].select(*KEYS, "target").with_columns(
        pl.Series("score", k1.predict_fp32(network, val, ids[2], mean, std, 128, device)))
    reference = pl.read_parquet(inputs / "vast_fold0.parquet")
    eval_feeds = folds.filter((pl.col("fold") == FOLD) & pl.col("is_lastval") & ~pl.col("es_release"))
    result = heldout.join(eval_feeds.select("feed_id"), on="feed_id", how="semi").sort(KEYS)
    if not result.select(*KEYS, "target").equals(reference.select(*KEYS, "target")):
        raise ValueError("K1s7 Vast reference candidate keys or labels differ")
    observed = nh.metric.ndcg_frame(result)
    expected = nh.metric.ndcg_frame(reference)
    delta = observed - expected
    report = dict(fold=FOLD, eval_feeds=eval_feeds.height, vast=expected, rtx4070=observed,
                  delta=delta, threshold=PARITY_LIMIT, passed=abs(delta) <= PARITY_LIMIT)
    k1.write_json(out / "PARITY.json", report)
    k1.write_parquet(result, out / "K1s7_fold0_eval.parquet")
    print(f"K1s7 parity {report}", flush=True)
    if not report["passed"]:
        raise ValueError(f"K1s7 parity failed: 4070 {observed:.9f}, Vast {expected:.9f}, delta {delta:+.9f}")
    return report


def test_datasets(inputs, root, saved):
    parts = k1.data.part_files(root / "test")
    native_parts = k1.data.part_files
    # Read complete feeds in 16-shard blocks. Their features and masks stay
    # per-feed, while the test histories and 104-column matrix stay bounded.
    for start in range(0, len(parts), 16):
        selected = parts[start:start + 16]

        def part_files(path, n_files=None):
            return selected if path == root / "test" else native_parts(path, n_files)

        with patch.object(k1.data, "part_files", part_files):
            yield load_dataset(inputs, root, "test", saved, "K")
        print(f"Test shards {start + 1}-{start + len(selected)}/{len(parts)}", flush=True)


def predict_test(inputs, root, out, saved, networks, device):
    frames = []
    for dataset in test_datasets(inputs, root, saved):
        ids = np.arange(len(dataset.lens))
        scores = np.zeros(len(dataset.frame), dtype=np.float32)
        for network, mean, std in networks:
            scores += k1.predict_fp32(network.to(device), dataset, ids, mean, std, 128, device) / len(networks)
            network.cpu()
            k1.release_memory(device)
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete or nonfinite test scores")
        frames.append(dataset.frame.select(*KEYS, "f1").with_columns(pl.Series("score", scores)))
        del dataset, scores
        k1.release_memory(device)
    frame = pl.concat(frames).sort(KEYS)
    if frame.height != 2_904_806 or frame["feed_id"].n_unique() != 28_595:
        raise ValueError("Incomplete released test")
    k1.write_parquet(frame.select(*KEYS, "score", "f1"), out / "test_pred.parquet")


def run_primary(inputs, root, out, folds, saved, recipe, device):
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    val = load_dataset(inputs, root, "val", saved, "K")
    if not val.frame["feed_id"].unique(maintain_order=True).equals(folds["feed_id"]):
        raise ValueError("Val feed order differs from the frozen release")
    scores = np.full(len(val.frame), np.nan, dtype=np.float32)
    networks = []
    for fold in range(5):
        ids = k1.fold_indices(folds, fold)
        mean, std = k1.normalize(val, ids[0], saved, "K")
        network = k1.fit_fold(val, ids, mean, std, saved, recipe, device, fold, 128,
                              out / "folds" / f"fold_{fold + 1}.pt")
        scores[nh.row_indices(val, ids[2])] = k1.predict_fp32(network, val, ids[2], mean, std, 128, device)
        networks.append((network.cpu(), mean, std))
        k1.release_memory(device)
    frame = k1.eval_frame(val, scores, folds)
    regular, groups = k1.score_eval(frame, folds)
    k1.write_parquet(frame, out / "val_pred.parquet")
    del val, frame
    k1.release_memory(device)
    val = load_dataset(inputs, root, "val", saved, "K", private=True)
    scores.fill(np.nan)
    for fold, (network, mean, std) in enumerate(networks):
        ids = k1.fold_indices(folds, fold)[2]
        scores[nh.row_indices(val, ids)] = k1.predict_fp32(network.to(device), val, ids, mean, std, 128, device)
        network.cpu()
        k1.release_memory(device)
    frame = k1.eval_frame(val, scores, folds)
    private, _ = k1.score_eval(frame, folds)
    k1.write_parquet(frame, out / "val_private_sim_pred.parquet")
    del val, frame, scores
    k1.release_memory(device)
    predict_test(inputs, root, out, saved, networks, device)
    metrics = dict(seconds=round(time.monotonic() - started, 1), eval_feeds=len(groups),
                   peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
    return metrics, {"regular": regular, "private_sim": private}


def execute(args, out):
    with ZipFile(args.input) as archive:
        extracted = sum(entry.file_size for entry in archive.infolist())
    if shutil.disk_usage(out).free < 30 * GIB + extracted + GIB:
        raise OSError("Less than 30 GiB disk reserve after extraction and output")
    if args.batch != 128 or args.arms or args.dry_run:
        raise ValueError("TAB53n uses K1 with batch 128")
    rss = track_memory()
    inputs, manifest = k1.extract(args.input.resolve(), out)
    root = k1.choose_data_root(args.data_root)
    k1.verify_raw(root, manifest)
    control, primary = manifest["cohorts"]
    for cohort, seed in zip((control, primary), (7, 3)):
        if (cohort["pre_seed"], cohort["epoch"], cohort["ft_seed"], cohort["arms"],
                cohort["tab53n"], manifest["source_checkpoints"][cohort["checkpoint"]]) != (
                53, 12, seed, ["K"], True, SOURCE):
            raise ValueError("Unexpected TAB53n experiment provenance")
    if args.preflight_only:
        k1.open_cohort(inputs, root, control, None)
        print("PREFLIGHT OK", flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The RTX 4070 must support CUDA BF16")
    torch.cuda.init()
    k1.runtime.AMP = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    k1.read_raw = read_raw
    nh.batches = sequential_batches
    device = torch.device("cuda")

    saved, recipe, folds = k1.open_cohort(inputs, root, control, None)
    gate = parity(inputs, root, out, control, saved, recipe, folds, device)
    del saved
    k1.release_memory(device)
    saved, recipe, folds = k1.open_cohort(inputs, root, primary, None)
    print("K1s3: parity passed, fitting five released folds", flush=True)
    work = out / primary["name"]
    metrics, scenarios = run_primary(inputs, root, work, folds, saved, recipe, device)
    paths = [out / "K1s7_fold0_eval.parquet", *work.glob("*_pred.parquet")]
    artifacts = {path.relative_to(out).as_posix(): k1.sha(path) for path in paths}
    k1.write_json(out / "RESULT.json", dict(
        parity=gate, K1s3=metrics, batch=128, peak_rss_bytes=rss(),
        EVAL_previously_examined=True, LASTVAL_EVAL={key: float(values.mean())
            for key, values in scenarios.items()}, artifacts=artifacts))


if __name__ == "__main__":
    k1.main(execute)
