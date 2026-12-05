"""Global (cross-feed) statistic tables for feature version v1 -> <cache_dir>/stats/*.parquet.
No val/test labels are used. Train labels only enter item_cand (cand_tr/pos_tr), never used for train feeds.
Usage: python -m src.stats [--only item_cand,hist,pop,covis]   (idempotent per table; --force to rebuild)
Design (see work/H4_v1_notes.md):
  * every table is restricted to items that are candidates in val+test (B) -> small;
  * all val+test counters (history counts, candidate counts, time-window popularity) EXCLUDE the contribution of
    the feed's own user: ukey = user_id if >0 else -(feed_id [+2^33 for test]); owner's rule (no future of same person);
  * hist/cand: stored globally + per-ukey tables, subtraction happens in data.build_part_v1;
    pop: exclusion done here (row-aligned tables pop_<split>);
  * co-visitation: top-50 neighbours b in B for anchors a in (val+test history items), 2 tables:
    covis_tr (30 train files) and covis_vt (val+test; own user subtracted at query time via user_pairs)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.data import load_cfg, part_files

TOP_ET = [1, 2, 3, 4]
HCOLS = ["n"] + [f"e{k}" for k in TOP_ET] + ["eo"]
ALPHA = 20.0
TR_HIST_FILES = 30
COVIS_TOP = 50
WIN = 3 * 3600


def paths(cfg=None):
    cfg = cfg or load_cfg()
    d = Path(cfg["cache_dir"]) / "stats"
    d.mkdir(parents=True, exist_ok=True)
    return Path(cfg["data_dir"]), d


def ukey_expr(split: str) -> pl.Expr:
    off = (1 << 33) if split == "test" else 0
    return pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(
        -(pl.col("feed_id").cast(pl.Int64) + off)).alias("ukey")


def _files(root: Path, split: str, n=None):
    return part_files(root / split, n)


def cand_items_vt(root: Path) -> pl.Series:
    s = []
    for sp in ("val", "test"):
        for f in _files(root, sp):
            s.append(pl.read_parquet(f, columns=["item_id"])["item_id"].explode().unique())
    return pl.concat(s).unique().sort()


def hist_long(f: Path, split: str) -> pl.DataFrame:
    d = pl.read_parquet(f, columns=["feed_id", "user_id", "history__item_id", "history__category_id", "history__event_type"])
    if split in ("val", "test"):
        d = d.with_columns(ukey_expr(split))
    keep = ["feed_id", "history__item_id", "history__category_id", "history__event_type"] + (["ukey"] if "ukey" in d.columns else [])
    d = d.select(keep).explode(["history__item_id", "history__category_id", "history__event_type"])
    return d.rename({"history__item_id": "item_id", "history__category_id": "cat", "history__event_type": "et"}).drop_nulls("item_id")


def hist_agg(long: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    et = pl.col("et")
    return long.group_by(keys).agg(
        pl.len().alias("n"), *[(et == k).sum().alias(f"e{k}") for k in TOP_ET],
        (~et.is_in(TOP_ET)).sum().alias("eo"))


def _merge(parts: list[pl.DataFrame], keys: list[str]) -> pl.DataFrame:
    return pl.concat(parts).group_by(keys).agg(pl.all().sum())


def build_item_cand(root, out, B):
    t0 = time.time()
    per, uc = {}, []
    for sp in ("val", "test"):
        ds = [pl.read_parquet(f, columns=["feed_id", "user_id", "item_id"]).with_columns(ukey_expr(sp)).select("ukey", "item_id")
              .explode("item_id") for f in _files(root, sp)]
        d = pl.concat(ds)
        per[sp] = d.group_by("item_id").len().rename({"len": f"cand_{sp[0]}"})
        uc.append(d.group_by(["ukey", "item_id"]).len().rename({"len": f"uc_{sp[0]}"}))
    ucv = uc[0].join(uc[1], on=["ukey", "item_id"], how="full", coalesce=True).fill_null(0)
    ucv.write_parquet(out / "user_cand.parquet")
    n_feeds = {sp: int(sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in _files(root, sp))) for sp in ("val", "test")}
    base = pl.DataFrame({"item_id": B}).join(per["val"], on="item_id", how="left").join(per["test"], on="item_id", how="left") \
        .with_columns(pl.col("cand_v").fill_null(0), pl.col("cand_t").fill_null(0)).with_columns(
        (pl.col("cand_v") + pl.col("cand_t")).alias("cand_vt"))
    acc, tot_c, tot_p = [], 0, 0.0
    files = _files(root, "train")
    for i, f in enumerate(files):
        d = pl.read_parquet(f, columns=["item_id", "target", "pos"]).explode(["item_id", "target", "pos"])
        tot_c += len(d)
        tot_p += float(d["target"].sum())
        acc.append(d.filter(pl.col("item_id").is_in(B.implode())).group_by("item_id").agg(
            pl.len().alias("cand_tr"), pl.col("target").sum().cast(pl.Float64).alias("pos_tr"),
            pl.col("pos").sum().cast(pl.Float64).alias("sumpos_tr")))
        if len(acc) >= 40:
            acc = [_merge(acc, ["item_id"])]
        if i % 64 == 0:
            print(f"item_cand train {i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    tr = _merge(acc, ["item_id"])
    prior = tot_p / tot_c
    tr = tr.with_columns(((pl.col("pos_tr") + ALPHA * prior) / (pl.col("cand_tr") + ALPHA)).alias("ctr_tr"),
                         (pl.col("sumpos_tr") / pl.col("cand_tr")).alias("mean_pos_tr")).drop("sumpos_tr")
    res = base.join(tr, on="item_id", how="left")
    res.write_parquet(out / "item_cand.parquet")
    (out / "meta.json").write_text(json.dumps({"n_feeds": n_feeds, "prior_ctr_tr": prior, "train_cands": tot_c}))
    print("item_cand", res.shape, f"{time.time()-t0:.0f}s")


def build_hist(root, out, B):
    t0 = time.time()
    it, ct, uit, uct = [], [], [], []
    for sp in ("val", "test"):
        for f in _files(root, sp):
            L = hist_long(f, sp)
            it.append(hist_agg(L, ["item_id"]).filter(pl.col("item_id").is_in(B.implode())))
            ct.append(hist_agg(L, ["cat"]))
            uit.append(hist_agg(L.filter(pl.col("item_id").is_in(B.implode())), ["ukey", "item_id"]))
            uct.append(hist_agg(L, ["ukey", "cat"]))
    item_vt = _merge(it, ["item_id"]).rename({c: f"vt_{c}" for c in HCOLS})
    cat_vt = _merge(ct, ["cat"]).rename({c: f"vt_{c}" for c in HCOLS})
    _merge(uit, ["ukey", "item_id"]).write_parquet(out / "user_item_hist.parquet")
    _merge(uct, ["ukey", "cat"]).write_parquet(out / "user_cat_hist.parquet")
    it, ct = [], []
    for f in _files(root, "train", TR_HIST_FILES):
        L = hist_long(f, "train")
        it.append(hist_agg(L, ["item_id"]).filter(pl.col("item_id").is_in(B.implode())))
        ct.append(hist_agg(L, ["cat"]))
    item_tr = _merge(it, ["item_id"]).rename({c: f"tr_{c}" for c in HCOLS})
    cat_tr = _merge(ct, ["cat"]).rename({c: f"tr_{c}" for c in HCOLS})
    item_vt.join(item_tr, on="item_id", how="full", coalesce=True).fill_null(0).write_parquet(out / "item_hist.parquet")
    cat_vt.join(cat_tr, on="cat", how="full", coalesce=True).fill_null(0).write_parquet(out / "cat_hist.parquet")
    print("hist done", f"{time.time()-t0:.0f}s")


def _gid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """dense group id of pairs (a, b)."""
    o = np.lexsort((b, a))
    new = np.r_[True, (a[o][1:] != a[o][:-1]) | (b[o][1:] != b[o][:-1])]
    g = np.empty(len(a), np.int64)
    g[o] = np.cumsum(new) - 1
    return g


def _win_counts(gid: np.ndarray, ts: np.ndarray, width: int | None) -> np.ndarray:
    """# rows (incl. self) with same group id within +-width sec (width None -> same calendar day)."""
    if width is None:
        key = (gid << 32) | (ts // 86400)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        return cnt[inv]
    key = (gid << 32) | ts
    srt = np.sort(key)
    return np.searchsorted(srt, key + width, "right") - np.searchsorted(srt, key - width, "left")


def build_pop(root, out):
    """pop_* = occurrences of the item in OTHER users' feeds of the same split within window / same day."""
    t0 = time.time()
    for sp in ("val", "test"):
        d = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id"]).with_columns(ukey_expr(sp))
                       for f in _files(root, sp)])
        lens = d["item_id"].list.len().to_numpy()
        feed = np.repeat(d["feed_id"].to_numpy(), lens)
        ukey = np.repeat(d["ukey"].to_numpy(), lens)
        ts = np.repeat(d["timestamp"].to_numpy().astype(np.int64), lens)
        item = d["item_id"].explode().to_numpy().astype(np.int64)
        cidx = np.concatenate([np.arange(m) for m in lens])
        fts = np.sort(d["timestamp"].to_numpy().astype(np.int64))
        nf_w = np.searchsorted(fts, ts + WIN, "right") - np.searchsorted(fts, ts - WIN, "left")
        day = np.sort(fts // 86400)
        nf_d = np.searchsorted(day, ts // 86400, "right") - np.searchsorted(day, ts // 86400, "left")
        gu = _gid(ukey, item)
        pw = _win_counts(item, ts, WIN) - _win_counts(gu, ts, WIN)
        pd_ = _win_counts(item, ts, None) - _win_counts(gu, ts, None)
        pl.DataFrame({"feed_id": feed, "cand_idx": cidx, "pop_win3h": pw.astype(np.float32),
                      "pop_day": pd_.astype(np.float32),
                      "nf_win3h": nf_w.astype(np.float32), "nf_day": nf_d.astype(np.float32)}) \
            .write_parquet(out / f"pop_{sp}.parquet")
        print("pop", sp, len(feed), f"{time.time()-t0:.0f}s")


def pairs(long: pl.DataFrame, A: pl.Series, B: pl.Series, extra: list[str]) -> pl.DataFrame:
    """Directed pairs (a in A, b in B, w) from adjacent history events (window 3, w=1/dist, both directions)."""
    long = long.select(["feed_id", "item_id"] + extra)
    outs = []
    for d in (1, 2, 3):
        x = long.with_columns(pl.col("item_id").shift(-d).over("feed_id").alias("y")).drop_nulls("y")
        x = x.filter(pl.col("item_id") != pl.col("y"))
        f1 = x.filter(pl.col("item_id").is_in(A.implode()) & pl.col("y").is_in(B.implode())).select(
            *extra, pl.col("item_id").alias("a"), pl.col("y").alias("b"))
        f2 = x.filter(pl.col("y").is_in(A.implode()) & pl.col("item_id").is_in(B.implode())).select(
            *extra, pl.col("y").alias("a"), pl.col("item_id").alias("b"))
        outs.append(pl.concat([f1, f2]).with_columns(pl.lit(1.0 / d, dtype=pl.Float32).alias("w")))
    return pl.concat(outs)


def top_neighbors(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("w", descending=True).group_by("a", maintain_order=True).head(COVIS_TOP)


def build_covis(root, out, B):
    t0 = time.time()
    A = []
    for sp in ("val", "test"):
        for f in _files(root, sp):
            A.append(hist_long(f, sp)["item_id"].unique())
    A = pl.concat(A).unique().sort()
    print("anchors", len(A), "cands", len(B), flush=True)
    up = []
    for sp in ("val", "test"):
        for f in _files(root, sp):
            p = pairs(hist_long(f, sp), A, B, ["ukey"])
            up.append(p.group_by(["ukey", "a", "b"]).agg(pl.col("w").sum()))
    up = _merge(up, ["ukey", "a", "b"])
    up.write_parquet(out / "user_pairs.parquet")
    top_neighbors(up.group_by(["a", "b"]).agg(pl.col("w").sum())).write_parquet(out / "covis_vt.parquet")
    print("covis_vt", len(up), f"{time.time()-t0:.0f}s", flush=True)
    del up
    acc = []
    for i, f in enumerate(_files(root, "train", TR_HIST_FILES)):
        p = pairs(hist_long(f, "train"), A, B, [])
        acc.append(p.group_by(["a", "b"]).agg(pl.col("w").sum()))
        if len(acc) >= 8:
            acc = [_merge(acc, ["a", "b"])]
        print("covis train", i, f"{time.time()-t0:.0f}s", flush=True)
    top_neighbors(_merge(acc, ["a", "b"])).write_parquet(out / "covis_tr.parquet")
    print("covis done", f"{time.time()-t0:.0f}s")


def main(only: set[str], force: bool):
    root, out = paths()
    B = cand_items_vt(root)
    for name, fn, outs in [
        ("item_cand", lambda: build_item_cand(root, out, B), ["item_cand.parquet"]),
        ("hist", lambda: build_hist(root, out, B), ["item_hist.parquet", "cat_hist.parquet"]),
        ("pop", lambda: build_pop(root, out), ["pop_val.parquet", "pop_test.parquet"]),
        ("covis", lambda: build_covis(root, out, B), ["covis_tr.parquet"]),
    ]:
        if name in only and (force or not all((out / o).exists() for o in outs)):
            fn()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="item_cand,hist,pop,covis")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(set(a.only.split(",")), a.force)
