"""Submission export: unique per-feed ranks (no ties) + strict validation vs sample_submission.

score -> rank inside feed: best gets M, worst gets 1 (exact in float32 for M<=300).
Ties in model score are broken by `tiebreak` column (desc) if given, then item_id (asc)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl


def to_unique_ranks(df: pl.DataFrame, score_col: str = "score", tiebreak: str | None = None) -> pl.DataFrame:
    keys = [score_col] + ([tiebreak] if tiebreak else []) + ["item_id"]
    desc = [True] + ([True] if tiebreak else []) + [False]
    ranked = (
        df.sort(["feed_id", *keys], descending=[False, *desc])
        .with_columns(pl.int_range(pl.len(), 0, -1).over("feed_id").alias("_r"))
    )
    return ranked.select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("_r").cast(pl.Float32).alias("score")
    )


def validate_submission(sub: pl.DataFrame, sample_path: str | Path) -> None:
    sample = pl.read_parquet(sample_path, columns=["feed_id", "item_id"])
    assert sub.columns == ["feed_id", "item_id", "score"], sub.columns
    assert sub.schema["feed_id"] == pl.Int32 and sub.schema["item_id"] == pl.Int32 and sub.schema["score"] == pl.Float32
    assert len(sub) == len(sample), (len(sub), len(sample))
    assert sub.null_count().to_numpy().sum() == 0, "nulls"
    assert sub["score"].is_finite().all(), "non-finite scores"
    assert sub.select(pl.struct("feed_id", "item_id").is_unique().all()).item(), "duplicate pairs"
    j = sample.join(sub, on=["feed_id", "item_id"], how="left")
    assert j["score"].null_count() == 0, "missing pairs vs sample_submission"
    ties = sub.group_by("feed_id").agg((pl.col("score").n_unique() < pl.len()).alias("t"))["t"].sum()
    assert ties == 0, f"{ties} feeds with tied scores"


def write_submission(pred: pl.DataFrame, out_path: str | Path, sample_path: str | Path,
                     score_col: str = "score", tiebreak: str | None = None) -> str:
    sub = to_unique_ranks(pred, score_col, tiebreak)
    validate_submission(sub, sample_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_parquet(out_path)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def blend_ranks(preds: list[pl.DataFrame], weights: list[float], how: str = "rank") -> pl.DataFrame:
    """Blend several (feed_id,item_id,score) frames inside each feed.
    how='rank': normalized rank in [0,1]; how='z': per-feed z-score."""
    out = None
    for i, (p, w) in enumerate(zip(preds, weights)):
        if how == "rank":
            col = ((pl.col("score").rank("average").over("feed_id") - 1) / (pl.len().over("feed_id") - 1).clip(1))
        else:
            col = ((pl.col("score") - pl.col("score").mean().over("feed_id")) / pl.col("score").std().over("feed_id").fill_null(1).clip(1e-9))
        q = p.select("feed_id", "item_id", (col * w).fill_nan(0).alias(f"s{i}"))
        out = q if out is None else out.join(q, on=["feed_id", "item_id"], how="inner")
    return out.select("feed_id", "item_id", pl.sum_horizontal([c for c in out.columns if c.startswith("s")]).alias("score"))
