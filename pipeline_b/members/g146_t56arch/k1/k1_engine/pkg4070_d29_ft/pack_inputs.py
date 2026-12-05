"""Assemble the transfer archive from the frozen v1 and ready TABPRE files."""
import os

for name in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import polars as pl

BASELINE_SHA = "e971f9a420cdfc6351575c4bafec23f47ce5ef8400d7dcacac3e72d64c6b0662"
FOLDS_SHA = "ee60de35ee1d22b11dea0adf71aa87f27010c71833713f7ec5cde4f0096ed146"
LASTVAL_SHA = "9ad0c5eec035560a6e5fbf4e7771d8d8ad350167428e0daba89b8f193ff23ca8"
KEYS = ("feed_id", "cand_idx", "item_id")
Z_BASE = ("cand_tr", "pos_tr", "ctr_tr", "mean_pos_tr")
Z_REL = ("ctr_tr_rk", "ctr_tr_z", "ctr_tr_dmax")
DENSE = "ih_tr_n_full"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 differs for {path.name}")
    return path


def pack(source, datasets, work):
    release = datasets / "gleb-n42-valtest-v1-407ada5d0b2f"
    v1 = json.loads((release / "n42_cache_manifest.json").read_text())
    tabpre = json.loads((source / "MANIFEST.json").read_text())
    manifest = {"files": {}, "raw": v1["raw_files"], "embeddings": v1["embeddings"], "splits": {}}
    weights = checked(source / "D29_epoch12.pt", BASELINE_SHA)
    folds = checked(datasets / "a2split/split_manifest_val_a2.parquet", FOLDS_SHA)
    mask = checked(datasets / "gleb-n18-lastval-9ad0c5ee/lastval_mask.parquet", LASTVAL_SHA)
    cache = {item["path"]: item["sha256"] for item in v1["cache_files"]}
    staging = work / "payload"
    staging.mkdir(parents=True, exist_ok=True)
    files = [(p.name, p) for p in (weights, folds, mask)]
    for split in ("val", "test"):
        counts = dict(rows=0, zero_shows=0, sparse=0, dense=0, parts=0)
        for name, entry in sorted(tabpre[split].items()):
            ready = checked(source / split / name, entry["sha256"])
            cache_name = f"cache/{split}/v1/{name}"
            original = checked(release / cache_name, cache[cache_name])
            base = pl.read_parquet(original, columns=[*KEYS, *Z_BASE, "ih_tr_n"]).sort(*KEYS[:2])
            side = pl.read_parquet(ready, columns=[*KEYS, *Z_BASE, *Z_REL, DENSE]).sort(*KEYS[:2])
            if len(base) != entry["rows"] or not base.select(KEYS).equals(side.select(KEYS).cast(base.select(KEYS).schema)):
                raise ValueError(f"Candidate keys differ for {split}/{name}")
            known = base["cand_tr"].fill_null(0) > 0
            if not base.filter(known).select(Z_BASE).cast(pl.Float32).equals(side.filter(known).select(Z_BASE)):
                raise ValueError(f"TABPRE changed shown candidates in {split}/{name}")
            if any(side[column].filter(~known).is_finite().fill_null(False).any() for column in (*Z_BASE, *Z_REL)):
                raise ValueError(f"TABPRE zero-show value stayed finite in {split}/{name}")
            dense = side[DENSE]
            if not dense.is_finite().fill_null(False).all() or (dense < 0).any():
                raise ValueError(f"Invalid full history counts in {split}/{name}")
            relpath = f"columns/{split}/{name}"
            target = staging / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            side.write_parquet(target)
            files.extend(((cache_name, original), (relpath, target)))
            counts["rows"] += len(side)
            counts["zero_shows"] += int((~known).sum())
            counts["sparse"] += int((base["ih_tr_n"] > 0).sum())
            counts["dense"] += int((dense > 0).sum())
            counts["parts"] += 1
        if counts["parts"] != 64:
            raise ValueError(f"Expected 64 {split} parts")
        manifest["splits"][split] = counts
    if len(cache) != 128:
        raise ValueError("Expected 128 v1 files")
    manifest["files"] = {name: sha(path) for name, path in files}
    manifest_path = staging / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    final = work / "gleb-pkg4070-d29-ft.zip"
    temp = final.with_suffix(".tmp")
    # Inputs are compressed Parquet or the original checkpoint. Store bytes unchanged.
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, path in files:
            archive.write(path, name)
        archive.write(manifest_path, manifest_path.name)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("CRC verification failed")
    temp.replace(final)
    print(json.dumps(dict(bytes=final.stat().st_size, sha256=sha(final), splits=manifest["splits"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    pack(args.source, args.datasets, args.work)
