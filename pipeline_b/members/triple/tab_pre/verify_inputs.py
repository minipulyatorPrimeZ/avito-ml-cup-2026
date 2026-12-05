"""CPU-only parity check for full stock TAB, ordered teacher labels, and v0."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("POLARS_MAX_THREADS", "POLARS_MAX_BLOCKING_THREAD_COUNT", "POLARS_ASYNC_THREAD_COUNT",
            "RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent
META = ROOT / "metadata"
PINS = {
    "table/MANIFEST.json": "9672f58d43a9f2b4e5266d5283c277e158883f14389c483bf052dcdc6d834534",
    "table/source_days.json": "ec591e0f9d3cc7f9a731ed5ae0bdee6ff597b1aa606934ddb7bc9b9cec37c620",
    "table/tabpre_norm.json": "56ea60dc4c0781ac92b47fc4f3e044672d454ce798bb9c0c62809ba9dfa713cd",
    "candidates/COMPLETE.json": "cd52b75bfb421af1e901203f80f019ab2c28107d6d8b4b9ce9a1bb55465a401a",
}
TEACHER_MANIFEST = "5c752e183e5df136c3a2b703d1c0bf5807308c280faa491e9324332eb1092e1f"
RELEASE = "ee60de35ee1d22b11dea0adf71aa87f27010c71833713f7ec5cde4f0096ed146"
LASTVAL = "9ad0c5eec035560a6e5fbf4e7771d8d8ad350167428e0daba89b8f193ff23ca8"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def key_sha(feeds, items):
    digest = hashlib.sha256()
    for values in (feeds, items):
        digest.update(np.asarray(values, dtype="<i8").tobytes())
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_release(data_root):
    # Pipeline B: release masks are data, located by AVITO_RELEASE (default: <this dir>/release as in the source).
    release_dir = Path(os.environ.get("AVITO_RELEASE", str(ROOT / "release")))
    release = release_dir / "split_manifest_val_a2.parquet"
    lastval = release_dir / "lastval_mask.parquet"
    need(sha(release) == RELEASE and sha(lastval) == LASTVAL, "Release SHA mismatch")
    canonical = pl.read_parquet(release).sort("feed_id")
    last = pl.read_parquet(lastval).sort("feed_id")
    val_sources = sorted((data_root / "val/impressions").glob("part-*.parquet"))
    need(len(val_sources) == 64, "Raw val should have 64 shards")
    raw = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"], parallel="none")
                     for p in val_sources]).sort("feed_id")
    need(raw.equals(canonical.select("feed_id", "user_id")), "Raw val keys differ from release")
    need(last.select("feed_id", "es_release").equals(canonical.select("feed_id", "es_release")),
         "LASTVAL masks differ from release")
    need(len(last) == 14423 and canonical["es_release"].sum() == 3615, "Release feed counts differ")
    eligible = last.filter(pl.col("is_lastval"))
    es = eligible["es_release"].sum()
    need((es, len(eligible) - es) == (3607, 10791), "LASTVAL ES/EVAL count differs")
    return {"release_feeds": len(last), "release_es": 3615, "lastval_es": es, "lastval_eval": len(eligible) - es}


def verify(args):
    release_qa = verify_release(args.data_root)
    for name, digest in PINS.items():
        need(sha(args.share_root / name) == digest, f"Source SHA mismatch: {name}")
    table_dir = args.share_root / "table"
    table = read(table_dir / "MANIFEST.json")
    baselines = {item["path"]: item for item in read(META / "V0_SHA256.json")}
    tfile = args.teacher_root / "MANIFEST.json"
    need(sha(tfile) == TEACHER_MANIFEST, "Teacher release SHA mismatch")
    teacher = read(tfile)["files"]
    raw_dir = args.data_root / "train/impressions"
    v0_dir = args.cache_root / "train/v0"
    parts = sorted(table["train"])
    need(len(parts) == 512 and baselines.keys() == set(parts), "Expected 512 pinned train names")
    need(set(parts) == {p.name for p in raw_dir.glob("part-*.parquet")}
         == {p.name for p in v0_dir.glob("part-*.parquet")}, "Raw, table or v0 inventory mismatch")
    need(set(teacher) == {Path(name).with_suffix(".npz").name for name in parts}
         == {p.name for p in (args.teacher_root / "train").glob("*.npz")}, "Teacher inventory mismatch")
    need(set(parts) == {p.name for p in (table_dir / "train").glob("part-*.parquet")}, "Table inventory mismatch")
    rows = feeds = exact_cache_files = 0
    positive_counts = []
    for index, name in enumerate(parts, 1):
        spec = table["train"][name]
        tspec = teacher[Path(name).with_suffix(".npz").name]
        need((spec["rows"], spec["feeds"], spec["keys_sha256"]) ==
             (tspec["rows"], tspec["feeds"], tspec["candidate_hash"]), f"Table vs teacher manifest: {name}")
        raw = pl.read_parquet(raw_dir / name, columns=["feed_id", "item_id", "target"], parallel="none")
        lens = raw["item_id"].list.len().to_numpy()
        ids = raw["feed_id"].to_numpy()
        items = raw["item_id"].explode().to_numpy()
        need(len(raw) == spec["feeds"] == raw["feed_id"].n_unique() and len(items) == spec["rows"]
             and key_sha(ids, items) == spec["keys_sha256"], f"Raw candidate order: {name}")
        raw_keys = raw.select("feed_id", "item_id").with_columns(
            pl.int_ranges(0, pl.col("item_id").list.len()).alias("cand_idx")
        ).explode("item_id", "cand_idx")
        v0 = pl.read_parquet(v0_dir / name, columns=["feed_id", "item_id", "cand_idx"], parallel="none")
        need(v0.cast(raw_keys.schema).equals(raw_keys), f"v0 candidate order: {name}")
        if args.exact_v0_sha:
            v0_path = v0_dir / name
            if v0_path.stat().st_size == baselines[name]["size"] and sha(v0_path) == baselines[name]["sha256"]:
                exact_cache_files += 1
            else:
                raise ValueError(f"v0 SHA differs from original: {name}")
        teacher_path = args.teacher_root / "train" / Path(name).with_suffix(".npz").name
        need(teacher_path.stat().st_size == tspec["size"] and sha(teacher_path) == tspec["sha256"],
             f"Teacher bytes: {name}")
        with np.load(teacher_path, allow_pickle=False) as label:
            need(np.array_equal(label["feed_id"], ids) and np.array_equal(label["lens"], lens)
                 and str(label["candidate_hash"].item()) == spec["keys_sha256"], f"Teacher order: {name}")
            scores = label["score"]
            need(scores.shape == (len(items),) and scores.dtype == np.float16 and np.isfinite(scores).all(),
                 f"Teacher scores: {name}")
        expected_table_schema = {key: pl.Float32 for key in table["train_physical"]}
        need(dict(pl.read_parquet_schema(table_dir / "train" / name)) == expected_table_schema,
             f"Wrong train sidecar columns: {name}")
        positive_counts.append(int((raw["target"].list.sum() > 0).sum()))
        feeds += len(raw)
        rows += len(items)
        if index % 64 == 0:
            print(f"{index}/512 shards checked", flush=True)
    expected = read(ROOT / "native/step_counts.json")["counts"]
    need(positive_counts == expected, "Full native positive-feed counts differ")
    order = [np.random.default_rng(53 * 100_003 + epoch).permutation(512).tolist() for epoch in range(1, 13)]
    return dict(train_shards=len(parts), raw_train_feeds=feeds, raw_train_candidates=rows,
                ordered_table_raw_teacher_and_v0_shards=len(parts), positive_train_feeds=sum(positive_counts),
                original_v0_byte_matches=exact_cache_files if args.exact_v0_sha else None,
                proposed_native_steps=12 * sum((n + 127) // 128 for n in positive_counts),
                proposed_epoch_order_sha256=hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest(),
                python_numpy=np.__version__, polars=pl.__version__, polars_threads=pl.thread_pool_size(),
                **release_qa)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "cache-root", "share-root", "teacher-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exact-v0-sha", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args)
    pending = args.output.with_suffix(".partial")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(args.output)
    print(json.dumps(result, indent=2), flush=True)
