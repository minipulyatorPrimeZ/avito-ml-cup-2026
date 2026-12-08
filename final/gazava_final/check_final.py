#!/usr/bin/env python3
"""Final submission hygiene & reference diff check (team GAZAVA).

Usage:
  python final/gazava_final/check_final.py <candidate.parquet> \\
      --sample ./competition/sample_submission.parquet \\
      [--ref <reference.parquet>] [--cache ./assembly/cache]

Hard checks (any failure -> FAIL, exit code 1):
  - schema and row count equal to sample_submission.parquet
  - (feed_id, item_id) key multiset identical to sample_submission.parquet
  - all scores finite with zero nulls
  - no multi-item feed with a constant score

Reported diagnostics:
  - sha256, float32 tie count, first-place ties, score range
  - optional comparison against --ref (per-feed Spearman, top-1 diff, max |diff|)
  - optional Public/Private split diagnostics when --cache contains canon masks
Peak RAM < 1 GB.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

K = ["feed_id", "item_id"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_pair(p):
    t = pl.read_parquet(p)
    return t, t.sort(K, maintain_order=True)


def struct(feed):
    st = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    ct = np.diff(np.r_[st, len(feed)])
    return st, ct


def ranks(v, fi, st):
    """Descending rank inside feed, ties broken by row order (stable) -> 0 = top."""
    o = np.lexsort((np.arange(len(v)), -v, fi))
    r = np.empty(len(v), np.int64)
    r[o] = np.arange(len(v)) - st[fi[o]]
    return r


def default_sample_path():
    if os.environ.get("AVITO_SAMPLE"):
        return Path(os.environ["AVITO_SAMPLE"])
    if os.environ.get("AVITO_DATA"):
        return Path(os.environ["AVITO_DATA"]) / "sample_submission.parquet"
    return Path("./competition/sample_submission.parquet")


def main():
    ap = argparse.ArgumentParser(description="Final GAZAVA submission hygiene checker")
    ap.add_argument("cand", help="candidate submission parquet")
    ap.add_argument("--sample", type=Path, default=default_sample_path(), help="sample_submission.parquet path")
    ap.add_argument("--ref", default="", help="optional reference submission parquet for rank/Spearman diff")
    ap.add_argument("--cache", type=Path, default=None, help="optional directory with feeds.npy / pub_canon_feed.npy / scored_canon_feed.npy")
    a = ap.parse_args()

    ok = True

    def chk(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")

    print("file:", a.cand)
    print("sha256:", sha256_file(a.cand))
    smp_raw, smp = load_pair(a.sample)
    c_raw, c = load_pair(a.cand)

    chk("schema = sample", c_raw.schema == smp_raw.schema, str(dict(c_raw.schema)))
    chk("rows = sample", c_raw.height == smp_raw.height, f"{c_raw.height} vs {smp_raw.height}")
    chk("keys identical to sample (multiset)", c.select(K).equals(smp.select(K)))
    dup = c.height - c.select(K).unique().height
    print(f"     duplicate keys in file: {dup} (sample: {smp.height - smp.select(K).unique().height})")

    s = c["score"].to_numpy()
    chk("scores finite, no nulls", c["score"].null_count() == 0 and np.isfinite(s).all())

    feed = c["feed_id"].to_numpy()
    st, ct = struct(feed)
    fi = np.repeat(np.arange(len(st)), ct)
    feeds = feed[st]

    mn = np.minimum.reduceat(s, st)
    mx = np.maximum.reduceat(s, st)
    chk("no feed with constant score", ((mx > mn) | (ct == 1)).all(), f"constant: {int(((mx == mn) & (ct > 1)).sum())}")

    o = np.lexsort((s, fi))
    ss = s[o]
    tie = (ss[1:] == ss[:-1]) & (fi[o][1:] == fi[o][:-1])
    tf = np.unique(fi[o][1:][tie])
    print(f"     ties as stored: {int(tie.sum())} tied neighbours in {len(tf)} feeds of {len(st)} (rows {len(s)}, feeds {len(st)})")

    r = ranks(s, fi, st)
    top = s == mx[fi]
    ntop = np.add.reduceat(top.astype(np.int64), st)
    print(f"     feeds with a tie for first place: {int((ntop > 1).sum())}")
    print(
        f"     score range [{s.min():.4f}; {s.max():.4f}], dtype {c_raw.schema['score']}, "
        f"row order equals sample: {c_raw.select(K).equals(smp_raw.select(K))}"
    )

    pub = scd = None
    if a.cache is not None and (a.cache / "feeds.npy").is_file():
        cf = np.load(a.cache / "feeds.npy")
        pub = np.load(a.cache / "pub_canon_feed.npy").astype(bool)
        scd = np.load(a.cache / "scored_canon_feed.npy").astype(bool)
        chk("feeds = team canon", np.array_equal(np.sort(cf), feeds), f"{len(feeds)}")
        oo = np.argsort(cf)
        pos = oo[np.searchsorted(cf[oo], feeds)]
        pub, scd = pub[pos], scd[pos]
        print(
            f"     scored feeds {int(scd.sum())}: Public {int((pub & scd).sum())}, "
            f"Private {int((~pub & scd).sum())}; not scored {int((~scd).sum())}"
        )

    if a.ref:
        print("reference:", a.ref)
        print("ref sha256:", sha256_file(a.ref))
        _, rf = load_pair(a.ref)
        chk("reference keys identical", rf.select(K).equals(c.select(K)))
        t = rf["score"].to_numpy()
        rr = ranks(t, fi, st)
        same_order = np.add.reduceat((r != rr).astype(np.int64), st) == 0
        t1 = np.add.reduceat(((r == 0) & (rr == 0)).astype(np.int64), st) == 1
        d = (r - rr).astype(np.float64)
        n = ct.astype(np.float64)
        rho = np.where(ct > 1, 1.0 - 6.0 * np.add.reduceat(d * d, st) / np.maximum(n * (n * n - 1.0), 1.0), 1.0)
        groups = (
            (("all scored", scd), ("Public", scd & pub), ("Private", scd & ~pub))
            if (scd is not None and pub is not None)
            else (("all feeds", np.ones(len(st), dtype=bool)),)
        )
        for nm, m in groups:
            print(
                f"     {nm:10s} feeds {int(m.sum()):6d}: same order {int((same_order & m).sum()):6d}, "
                f"different top-1 {int((~t1 & m).sum()):6d} ({100 * (~t1 & m).sum() / m.sum():.2f}%), "
                f"Spearman mean {rho[m].mean():.5f} min {rho[m].min():.3f}"
            )
        print(f"     byte-identical scores: {bool(np.array_equal(s, t))}; max |diff| {np.abs(s - t).max():.3g}")

    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
