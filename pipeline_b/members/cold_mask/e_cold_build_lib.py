import numpy as np, polars as pl
from scipy.special import ndtri
from bank_lib import align

def wzp(v, st, ct):
    fi = np.repeat(np.arange(len(st)), ct); v = v.astype(np.float64)
    mu = np.add.reduceat(v, st) / ct; dd = v - mu[fi]
    sd = np.maximum(np.sqrt(np.add.reduceat(dd * dd, st) / np.maximum(ct - 1, 1)), 1e-9)
    z = np.clip(dd / sd[fi], -3, 3)
    o = np.lexsort((v, fi)); r = np.empty(len(v)); r[o] = np.arange(len(v)) - np.repeat(st, ct)
    return 0.5 * z + 0.5 * ndtri((r + 0.5) / ct[fi])


def load(B, p):
    df = pl.read_parquet(p)
    sc = 'score' if 'score' in df.columns else [c for c in df.columns if c not in ('feed_id', 'item_id')][0]
    v, s = align(B, df.select('feed_id', 'item_id', pl.col(sc).cast(pl.Float64).alias('score'))); assert v is not None, (p, s)
    return v

