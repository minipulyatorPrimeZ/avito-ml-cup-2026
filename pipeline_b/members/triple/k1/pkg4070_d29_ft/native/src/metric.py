"""Exact competition metric: full NDCG per feed, binary gain, log2 discount,
pessimistic ties (negatives ranked above positives on equal score),
feed without positives -> 1.0, unweighted mean over feeds.
Matches baseline_official/calculate_metrics.py (independent NumPy check)."""
from __future__ import annotations

import numpy as np
import polars as pl


def ndcg_per_feed(feed_id: np.ndarray, target: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_feed_ids, ndcg_array). Inputs are aligned 1-D arrays, any order."""
    feed_id = np.asarray(feed_id)
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(feed_id, kind="stable")
    f, t, s = feed_id[order], target[order], score[order]
    bounds = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]
    max_len = int(np.max(np.diff(bounds))) if len(f) else 0
    disc = 1.0 / np.log2(np.arange(max_len) + 2)
    out = np.empty(len(bounds) - 1)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        lab = t[a:b]
        ideal_n = int(lab.sum())
        if ideal_n == 0:
            out[i] = 1.0
            continue
        # lexsort: last key primary -> sort by -score, ties broken by label ascending (negatives first)
        ranked = lab[np.lexsort((lab, -s[a:b]))]
        out[i] = np.dot(ranked, disc[: b - a]) / disc[:ideal_n].sum()
    return f[bounds[:-1]], out


def ndcg(feed_id, target, score) -> float:
    return float(ndcg_per_feed(feed_id, target, score)[1].mean())


def ndcg_frame(df: pl.DataFrame, score_col: str = "score") -> float:
    return ndcg(df["feed_id"].to_numpy(), df["target"].to_numpy(), df[score_col].to_numpy())


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    """a, b: per-feed NDCG arrays aligned on the same feeds. Returns delta=mean(a-b) and 95% CI."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "se": float(boots.std()),
            "n_feeds": int(len(d)), "passed": bool(lo > 0)}
