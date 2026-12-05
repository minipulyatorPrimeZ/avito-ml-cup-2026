"""Feed parquet -> candidate-level feature table (one row per candidate), cached per part file.

Usage (CLI):  python -m src.data --split val            # all part files
              python -m src.data --split train --n-files 30   # evenly spaced subset
Cache: <cache_dir>/<split>/<version>/<part-name>.parquet   (--version v1: v0 + stats features, see add_v1 / src/stats.py)

Feature set v0 (all computed inside the split, no labels used):
  base: f1..f5, category_id, emb_missing, dot, cos (user·item), M (feed size)
  history: hist_len, h_cos_mean (cos to mean history emb), h_cos_last10, h_cos_max, h_cos_top5,
           cat_share_hist (share of candidate category in full history), cat_share_hist32,
           cat_first_pos (index of most recent same-category event, 999 if none)
  feed context: cat_share_feed (share of same category among the feed's candidates)
  within-feed relative (added in add_relative): <col>_rk (pct rank), <col>_z (z-score), <col>_dmax
Columns also kept: feed_id, timestamp, user_id, item_id, cand_idx, target (train/val), pos (train).
Extend by adding functions; bump FEATURE_VERSION when semantics change."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

FEATURE_VERSION = "v0"  # on-disk base cache version
RELATIVE_FEATURE_VERSION = 2  # computed at load time, never stored in v0/v1
CAND_LIST = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
REL_COLS = ["f1", "f2", "f3", "f4", "f5", "dot", "cos", "h_cos_mean", "h_cos_max", "cat_share_hist"]


def load_cfg() -> dict:
    # pipeline B: paths come from AVITO_DATA / AVITO_CACHE; config.json is optional
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8")) if Path("config.json").is_file() else {}
    cfg["data_dir"] = os.environ.get("AVITO_DATA", cfg.get("data_dir", "data"))
    cfg["cache_dir"] = os.environ.get("AVITO_CACHE", cfg.get("cache_dir", "cache"))
    return cfg


def open_embeddings(split_dir: Path) -> np.memmap:
    meta = json.loads((split_dir / "item_embeddings" / "data.meta").read_text())
    return np.memmap(split_dir / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta["order"])


def part_files(split_dir: Path, n_files: int | None = None) -> list[Path]:
    files = sorted((split_dir / "impressions").glob("part-*.parquet"))
    if n_files and n_files < len(files):
        idx = np.linspace(0, len(files) - 1, n_files).round().astype(int)
        files = [files[i] for i in sorted(set(idx))]
    return files


def _gather(emb: np.memmap, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    missing = idx < 0
    vec = np.zeros((len(idx), emb.shape[1]), dtype=np.float32)
    if (~missing).any():
        vec[~missing] = emb[idx[~missing]].astype(np.float32)
    return vec, missing


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def build_part(path: Path, emb: np.memmap) -> pl.DataFrame:
    df = pl.read_parquet(path)
    has_t, has_pos = "target" in df.columns, "pos" in df.columns
    lens = df["item_id"].list.len().to_numpy()
    hlens = df["history__item_id"].list.len().to_numpy()
    off = np.r_[0, np.cumsum(lens)]
    hoff = np.r_[0, np.cumsum(hlens)]
    c = {k: df[k].explode().to_numpy() for k in CAND_LIST}
    h_idx = df["history__item_id__embedding_idx"].explode().drop_nulls().to_numpy() if hlens.sum() else np.array([], int)
    h_cat = df["history__category_id"].explode().drop_nulls().to_numpy() if hlens.sum() else np.array([], int)
    users = np.stack(df["user_embedding"].to_numpy()).astype(np.float32) if len(df) else np.zeros((0, 128), np.float32)
    n = int(off[-1])
    cand_vec, cand_miss = _gather(emb, c["item_id__embedding_idx"].astype(np.int64))
    cand_u = _unit(cand_vec)
    out = {k: np.full(n, np.nan, dtype=np.float32) for k in
           ["dot", "cos", "h_cos_mean", "h_cos_last10", "h_cos_max", "h_cos_top5",
            "cat_share_hist", "cat_share_hist32", "cat_first_pos", "cat_share_feed"]}
    hist_len = np.repeat(hlens, lens).astype(np.float32)
    for i in range(len(df)):
        a, b = off[i], off[i + 1]
        u = users[i]
        cv = cand_vec[a:b]
        out["dot"][a:b] = cv @ u
        out["cos"][a:b] = cand_u[a:b] @ _unit(u[None])[0]
        cats = c["category_id"][a:b]
        _, inv, cnt = np.unique(cats, return_inverse=True, return_counts=True)
        out["cat_share_feed"][a:b] = cnt[inv] / (b - a)
        ha, hb = hoff[i], hoff[i + 1]
        if hb > ha:
            hv, hm = _gather(emb, h_idx[ha:hb].astype(np.int64))
            hu = _unit(hv[~hm]) if (~hm).any() else None
            if hu is not None and len(hu):
                sims = cand_u[a:b] @ hu.T                       # (M, H')
                out["h_cos_mean"][a:b] = cand_u[a:b] @ _unit(hu.mean(0)[None])[0]
                out["h_cos_last10"][a:b] = cand_u[a:b] @ _unit(hu[:10].mean(0)[None])[0]
                out["h_cos_max"][a:b] = sims.max(1)
                k = min(5, sims.shape[1])
                out["h_cos_top5"][a:b] = np.sort(sims, axis=1)[:, -k:].mean(1)
            hc = h_cat[ha:hb]
            eq = cats[:, None] == hc[None, :]
            out["cat_share_hist"][a:b] = eq.mean(1)
            out["cat_share_hist32"][a:b] = eq[:, :32].mean(1)
            first = np.where(eq.any(1), eq.argmax(1), 999)
            out["cat_first_pos"][a:b] = first
    cols = {
        "feed_id": np.repeat(df["feed_id"].to_numpy(), lens),
        "timestamp": np.repeat(df["timestamp"].to_numpy(), lens),
        "user_id": np.repeat(df["user_id"].to_numpy(), lens),
        "item_id": c["item_id"],
        "cand_idx": np.concatenate([np.arange(m) for m in lens]) if n else np.array([], int),
        "M": np.repeat(lens, lens).astype(np.float32),
        "category_id": c["category_id"],
        **{f: c[f].astype(np.float32) for f in ["f1", "f2", "f3", "f4", "f5"]},
        "emb_missing": cand_miss.astype(np.float32),
        "hist_len": hist_len,
        **out,
    }
    if has_t:
        cols["target"] = df["target"].explode().to_numpy().astype(np.int8)
    if has_pos:
        cols["pos"] = df["pos"].explode().to_numpy().astype(np.float32)
    return pl.DataFrame(cols)


def add_relative(df: pl.DataFrame, cols: list[str] = REL_COLS) -> pl.DataFrame:
    exprs = []
    for col in cols:
        raw = pl.col(col).fill_nan(None)
        x = pl.when(raw.is_finite()).then(raw).otherwise(None)
        exprs += [
            ((x.rank("average").over("feed_id") - 1) / (x.count().over("feed_id") - 1).clip(1)).alias(f"{col}_rk"),
            ((x - x.mean().over("feed_id")) / x.std().over("feed_id").fill_null(1).clip(1e-6)).alias(f"{col}_z"),
            (x - x.max().over("feed_id")).alias(f"{col}_dmax"),
        ]
    return df.with_columns(exprs).with_columns(
        [pl.col(f"{col}_{suffix}").fill_null(float("nan")) for col in cols for suffix in ("rk", "z", "dmax")]
    )


V1_REL_COLS = ["ctr_tr", "ih_vt_n", "pop_win3h_rate", "covis_vt_sum50", "covis_tr_sum50"]
_STATS: dict = {}


def _stats(cfg: dict) -> dict:
    if not _STATS:
        d = Path(cfg["cache_dir"]) / "stats"
        for n in ["item_cand", "user_cand", "item_hist", "cat_hist", "user_item_hist", "user_cat_hist",
                  "covis_vt", "covis_tr", "user_pairs", "pop_val", "pop_test"]:
            _STATS[n] = pl.read_parquet(d / f"{n}.parquet")
        _STATS["meta"] = json.loads((d / "meta.json").read_text())
    return _STATS


def add_v1(v0: pl.DataFrame, part: Path, split: str, cfg: dict) -> pl.DataFrame:
    """Attach stats-based features (v1) to a v0 part table. All val/test counters exclude the contribution of the
    feed's own user (user_id>0: all their feeds in val+test; user_id=0: the feed itself). See src/stats.py."""
    assert split in ("val", "test"), "v1 stats features are defined for val/test only (train would leak labels)"
    S = _stats(cfg)
    from src.stats import HCOLS, ukey_expr
    other = "test" if split == "val" else "val"
    sk, ok = split[0], other[0]
    nf = S["meta"]["n_feeds"]
    raw = pl.read_parquet(part, columns=["feed_id", "user_id", "history__item_id"])
    ukeys = raw.with_columns(ukey_expr(split)).select("feed_id", "ukey")
    d = v0.join(ukeys, on="feed_id", how="left")
    d = d.join(S["item_cand"], on="item_id", how="left").join(
        S["user_cand"].select("ukey", "item_id", "uc_v", "uc_t"), on=["ukey", "item_id"], how="left")
    d = d.with_columns(pl.col("uc_v").fill_null(0), pl.col("uc_t").fill_null(0)).with_columns(
        (pl.col("cand_vt") - pl.col("uc_v") - pl.col("uc_t")).clip(0).alias("cand_vt_ex"),
        ((pl.col(f"cand_{sk}") - pl.col(f"uc_{sk}")).clip(0) / nf[split] * 1000).alias("cand_same_rate"),
        ((pl.col(f"cand_{ok}") - pl.col(f"uc_{ok}")).clip(0) / nf[other] * 1000).alias("cand_other_rate"))
    d = d.drop("cand_v", "cand_t", "cand_vt", "uc_v", "uc_t").rename({"cand_vt_ex": "cand_vt"})
    d = d.with_columns(pl.col("cand_vt").log1p(), pl.col("cand_tr").fill_null(0).log1p(),
                       pl.col("pos_tr").fill_null(0).log1p(),
                       pl.col("ctr_tr").fill_null(S["meta"]["prior_ctr_tr"]))
    # history counters: item and category, global minus own user
    for name, key, tab, utab, ucol in [("ih", "item_id", "item_hist", "user_item_hist", "item_id"),
                                       ("ch", "category_id", "cat_hist", "user_cat_hist", "cat")]:
        t = S[tab].rename({ucol: key}) if ucol != key else S[tab]
        u = S[utab].rename({ucol: key} if ucol != key else {}).rename({c: f"u_{c}" for c in HCOLS})
        t = t.with_columns(pl.col(key).cast(d.schema[key]))
        u = u.with_columns(pl.col(key).cast(d.schema[key]))
        d = d.join(t, on=key, how="left").join(u, on=["ukey", key], how="left")
        ex = []
        for c in HCOLS:
            ex.append((pl.col(f"vt_{c}").fill_null(0) - pl.col(f"u_{c}").fill_null(0)).clip(0).log1p().alias(f"{name}_vt_{c}"))
            ex.append(pl.col(f"tr_{c}").fill_null(0).log1p().alias(f"{name}_tr_{c}"))
        d = d.with_columns(ex).drop([f"{p}_{c}" for p in ("vt", "tr", "u") for c in HCOLS])
    # time popularity (other users only), rates normalised by #feeds in window to be comparable val<->test
    d = d.join(S[f"pop_{split}"], on=["feed_id", "cand_idx"], how="left").with_columns(
        (pl.col("pop_win3h") / pl.col("nf_win3h") * 100).alias("pop_win3h_rate"),
        (pl.col("pop_day") / pl.col("nf_day") * 100).alias("pop_day_rate"),
        pl.col("pop_win3h").alias("_raw_pop_win3h"), pl.col("pop_day").alias("_raw_pop_day")).drop(
        "pop_win3h", "pop_day", "nf_win3h", "nf_day")
    # co-visitation: candidate vs last K events of the feed's history
    h = raw.with_columns(ukey_expr(split)).select("feed_id", "ukey", pl.col("history__item_id").list.head(50).alias("a")) \
        .explode("a").drop_nulls("a").with_columns(pl.int_range(pl.len()).over("feed_id").alias("rk"))
    cands = d.select("feed_id", pl.col("item_id").alias("b")).unique()
    for tab in ("vt", "tr"):
        cv = S[f"covis_{tab}"]
        j = h.join(cv.with_columns(pl.col("a").cast(h.schema["a"]), pl.col("b").cast(cands.schema["b"])), on="a", how="inner") \
            .join(cands, on=["feed_id", "b"], how="inner")
        if tab == "vt":
            up = S["user_pairs"].select("ukey", pl.col("a").cast(h.schema["a"]), pl.col("b").cast(cands.schema["b"]),
                                        pl.col("w").alias("wu"))
            j = j.join(up, on=["ukey", "a", "b"], how="left").with_columns(
                (pl.col("w") - pl.col("wu").fill_null(0)).clip(0).alias("w"))
        agg = j.group_by("feed_id", "b").agg(
            pl.col("w").sum().alias(f"covis_{tab}_sum50"), pl.col("w").max().alias(f"covis_{tab}_max50"),
            pl.col("w").filter(pl.col("rk") < 10).sum().alias(f"covis_{tab}_sum10"),
            pl.col("w").filter(pl.col("rk") < 10).max().alias(f"covis_{tab}_max10")).rename({"b": "item_id"})
        d = d.join(agg, on=["feed_id", "item_id"], how="left")
        d = d.with_columns([pl.col(c).fill_null(0) for c in agg.columns if c.startswith("covis")])
    return d.drop("ukey")


def build_split(split: str, n_files: int | None = None, cfg: dict | None = None, version: str = FEATURE_VERSION) -> list[Path]:
    cfg = cfg or load_cfg()
    split_dir = Path(cfg["data_dir"]) / split
    root = Path(cfg["cache_dir"]) / split
    out_dir = root / version
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = None
    done = []
    for p in part_files(split_dir, n_files):
        o = out_dir / p.name
        if not o.exists():
            if version == "v0":
                emb = open_embeddings(split_dir) if emb is None else emb
                build_part(p, emb).write_parquet(o)
            elif version == "v1":
                v0 = root / "v0" / p.name
                if not v0.exists():
                    emb = open_embeddings(split_dir) if emb is None else emb
                    (root / "v0").mkdir(exist_ok=True)
                    build_part(p, emb).write_parquet(v0)
                add_v1(pl.read_parquet(v0), p, split, cfg).write_parquet(o)
            else:
                raise ValueError(version)
        done.append(o)
    return done


def load_cached(split: str, n_files: int | None = None, cfg: dict | None = None, relative: bool = True,
                version: str = FEATURE_VERSION) -> pl.DataFrame:
    paths = build_split(split, n_files, cfg, version)
    df = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
    return add_relative(df, REL_COLS + (V1_REL_COLS if version == "v1" else [])) if relative else df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-files", type=int, default=None)
    ap.add_argument("--version", default=FEATURE_VERSION)
    a = ap.parse_args()
    paths = build_split(a.split, a.n_files, version=a.version)
    print(f"{len(paths)} parts cached for {a.split}")
