"""04.12: sanity of members' test predictions: per-feed z-score corr of each member with leave-one-out mean of others (test and val)."""
import sys
import numpy as np
import pyarrow.parquet as pq
R = r"D:\avitoTech\competition\runs"
RUNS = sys.argv[1].split(",")


def load(run, fn):
    t = pq.read_table(f"{R}\{run}\{fn}", columns=["feed_id", "item_id", "score"])
    f, it = t.column("feed_id").to_numpy().astype(np.int64), t.column("item_id").to_numpy().astype(np.int64)
    o = np.lexsort((it, f))
    return f[o], it[o], t.column("score").to_numpy()[o].astype(np.float64)


for fn in ("val_pred.parquet", "submission.parquet"):
    Z = []
    for r in RUNS:
        f, it, s = load(r, fn)
        if not Z:
            f0, it0 = f, it
            st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
            ln = np.diff(np.r_[st, len(f)])
            g = np.repeat(np.arange(len(st)), ln)
        else:
            assert (f == f0).all() and (it == it0).all(), r
        mu = np.bincount(g, s) / ln
        sd = np.sqrt(np.bincount(g, (s - mu[g]) ** 2) / ln)
        Z.append((s - mu[g]) / (sd[g] + 1e-9))
    Z = np.array(Z)
    tot = Z.sum(0)
    print(fn, "rows", len(f0), "feeds", len(st))
    for k, r in enumerate(RUNS):
        loo = (tot - Z[k]) / (len(RUNS) - 1)
        c = np.corrcoef(Z[k], loo)[0, 1]
        print(f"  {r:34s} corr with others {c:.4f}")
