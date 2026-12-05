"""fedos: export member scores as parquet (feed_id Int32, item_id Int32, score Float32) + SHA256.

For every member and split, two files:

* ``<member>__trainonly__<split>.parquet``  the member as it left training (no val label read);
* ``<member>__ft__<split>.parquet``         its out-of-fold fine-tune on val (val: OOF, test: mean of 15 fold models).

And, when there are members with both branches, the package's mix of them
(``avito_ranker.ensemble.build``: within-feed z-scores, members averaged per
branch, ``0.5 z(fine-tuned) + 0.5 z(train-only)``):
``<pool>__final__<split>.parquet``.

Rows are in the flat order of the package (feeds sorted by (timestamp, feed_id),
candidates in parquet order); keys come from ``flat/<split>/feeds.parquet``
and ``cand_item_id.npy``. Scores are raw (ties are possible); rank them with
our own exporter before a submission. Writes ``SHA256SUMS.txt`` and
``export_report.json`` (row counts, val NDCG by the package's metric) in
``--out-dir``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker.data.flatten import feed_offsets, read_feeds, read_flat
from avito_ranker.ensemble.zscore import feed_rank_z
from avito_ranker.metrics import ndcg

OFFICIAL = {"val": (14_423, 1_389_971), "test": (28_595, 2_904_806)}
INT32 = np.iinfo(np.int32)


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_keys(split: str, official: bool) -> dict:
    feeds = read_feeds(split)
    sizes = feeds["M"].to_numpy().astype(np.int64)
    offsets = feeds["cand_off"].to_numpy().astype(np.int64)
    if not np.array_equal(offsets, feed_offsets(sizes)):
        raise ValueError(f"{split}: candidate offsets are not contiguous")
    feed_ids = feeds["feed_id"].to_numpy().astype(np.int64)
    items = np.asarray(read_flat(split, "cand_item_id", mmap=False)).astype(np.int64)
    if len(items) != sizes.sum():
        raise ValueError(f"{split}: {len(items)} item ids for {sizes.sum()} candidate rows")
    if official and (len(sizes), len(items)) != OFFICIAL[split]:
        raise ValueError(f"{split}: {len(sizes)} feeds / {len(items)} rows, expected {OFFICIAL[split]}")
    if len(np.unique(feed_ids)) != len(feed_ids):
        raise ValueError(f"{split}: repeated feed ids")
    for name, values in (("feed_id", feed_ids), ("item_id", items)):
        if values.min() < INT32.min or values.max() > INT32.max:
            raise ValueError(f"{split}: {name} does not fit Int32")
    targets = None
    if split == "val":
        targets = np.asarray(read_flat(split, "cand_target", mmap=False)).astype(np.float64)
    return {"sizes": sizes, "offsets": offsets, "feed_id": np.repeat(feed_ids, sizes).astype(np.int32),
            "item_id": items.astype(np.int32), "targets": targets}


def zscore(keys: dict, scores: np.ndarray) -> np.ndarray:
    return feed_rank_z(keys["offsets"], keys["sizes"], np.asarray(scores, np.float32))[:, 1]


def write_parquet(keys: dict, scores: np.ndarray, name: str, out_dir: Path, tmp_dir: Path) -> tuple[str, int]:
    frame = pl.DataFrame({
        "feed_id": pl.Series("feed_id", keys["feed_id"], dtype=pl.Int32),
        "item_id": pl.Series("item_id", keys["item_id"], dtype=pl.Int32),
        "score": pl.Series("score", np.asarray(scores, np.float32), dtype=pl.Float32),
    })
    local = tmp_dir / name
    frame.write_parquet(local, compression="zstd")
    digest = sha256(local)
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / (name + ".part")
    shutil.copyfile(local, part)
    os.replace(part, out_dir / name)
    return digest, local.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members-root", type=Path, required=True,
                        help="folder with one sub-folder per member (its predictions/ inside)")
    parser.add_argument("--members", nargs="+", required=True)
    parser.add_argument("--ft-tag", required=True, help="file_tag of the fine-tune recipe")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tmp-dir", type=Path, required=True, help="local scratch folder")
    parser.add_argument("--pool-name", default=None, help="name of the mixed file (default: pool<N>)")
    parser.add_argument("--ft-branch", default="ft", help="branch suffix in parquet filename (default: ft)")
    parser.add_argument("--no-official-check", action="store_true", help="skip the official row counts (tests)")
    args = parser.parse_args()

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    report = {"members": args.members, "ft_tag": args.ft_tag, "files": {}, "val_ndcg": {},
              "duplicate_key_rows": {}, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for split in ("val", "test"):
        keys = split_keys(split, official=not args.no_official_check)
        pairs = pl.DataFrame({"f": keys["feed_id"], "i": keys["item_id"]})
        report["duplicate_key_rows"][split] = int(pairs.height - pairs.unique().height)
        n_rows = len(keys["item_id"])
        branches: dict[str, list[np.ndarray]] = {"trainonly": [], "ft": []}
        for member in args.members:
            folder = args.members_root / member / "predictions"
            sources = {"trainonly": folder / f"nn_{member}_trainonly_{split}.npy",
                       "ft": folder / f"nn_{member}_{args.ft_tag}_{'val_oof' if split == 'val' else 'test'}.npy"}
            for branch, source in sources.items():
                if not source.exists():
                    print(f"[fedos] {source.name}: absent, skipped", flush=True)
                    continue
                scores = np.load(source)
                if scores.shape != (n_rows,) or not np.isfinite(scores).all():
                    raise ValueError(f"{source}: shape {scores.shape} (expected {n_rows}) or non-finite values")
                branches[branch].append(scores)
                out_branch = args.ft_branch if branch == "ft" else branch
                name = f"{member}__{out_branch}__{split}.parquet"
                digest, size = write_parquet(keys, scores, name, args.out_dir, args.tmp_dir)
                report["files"][name] = {"sha256": digest, "bytes": size, "rows": n_rows}
                if keys["targets"] is not None:
                    report["val_ndcg"][name] = ndcg(scores, keys["targets"], keys["offsets"], keys["sizes"])
                print(f"[fedos] {name}: {n_rows:,} rows, sha256 {digest[:16]}"
                      + (f", val NDCG {report['val_ndcg'][name]:.5f}" if name in report["val_ndcg"] else ""),
                      flush=True)
        if branches["trainonly"] and branches["ft"]:
            pooled = {b: np.mean([zscore(keys, s) for s in branches[b]], 0) for b in branches}
            final = 0.5 * zscore(keys, pooled["ft"]) + 0.5 * zscore(keys, pooled["trainonly"])
            pool = args.pool_name or f"pool{len(args.members)}"
            name = f"{pool}__final__{split}.parquet"
            digest, size = write_parquet(keys, final, name, args.out_dir, args.tmp_dir)
            report["files"][name] = {"sha256": digest, "bytes": size, "rows": n_rows,
                                     "recipe": "0.5 z(mean z ft) + 0.5 z(mean z trainonly)"}
            if keys["targets"] is not None:
                for label, values in (("ft_pool", pooled["ft"]), ("trainonly_pool", pooled["trainonly"]), (name, final)):
                    report["val_ndcg"][label] = ndcg(values, keys["targets"], keys["offsets"], keys["sizes"])
                print(f"[fedos] val NDCG: pool of fine-tuned {report['val_ndcg']['ft_pool']:.5f}, pool of train-only "
                      f"{report['val_ndcg']['trainonly_pool']:.5f}, mix {report['val_ndcg'][name]:.5f}", flush=True)
            print(f"[fedos] {name}: {n_rows:,} rows, sha256 {digest[:16]}", flush=True)

    sums = sorted((p.name, sha256(p)) for p in args.out_dir.glob("*.parquet"))
    (args.out_dir / "SHA256SUMS.txt").write_text("".join(f"{digest}  {name}\n" for name, digest in sums))
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = args.out_dir / "export_report.json.part"
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, args.out_dir / "export_report.json")
    print(f"[fedos] {len(report['files'])} files, SHA256SUMS.txt and export_report.json in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
