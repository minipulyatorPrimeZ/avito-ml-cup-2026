"""04.12: paired val NDCG difference X − Y by feed-length bucket (and length-reweighted to public).
usage: python pair_by_len.py X Y   (X, Y — paired_v2 specs: run or a+b+c z-sum)"""
import sys

import numpy as np

sys.path.insert(0, r"D:\avitoTech\competition")
_argv = sys.argv[:]
sys.argv = sys.argv[:1]
import paired_v2 as pv  # noqa: E402
sys.argv = _argv
from common import ndcg_per_feed  # noqa: E402


def feed_nd(spec):
    parts = spec.split("+")
    f, y, z, it = pv.load(parts[0], "val_pred.parquet")
    s = z.copy()
    for r in parts[1:]:
        f2, _, z2, it2 = pv.load(r, "val_pred.parquet")
        assert (f2 == f).all() and (it2 == it).all()
        s = s + z2
    ff, nd = ndcg_per_feed(f, s, y)
    n = np.bincount(np.searchsorted(ff, f), minlength=len(ff))
    return ff, nd, n


fa, na, ln = feed_nd(sys.argv[1])
fb, nb, _ = feed_nd(sys.argv[2])
assert (fa == fb).all()
d = na - nb
edges = [0, 30, 60, 100, 150, 1000]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ln >= lo) & (ln < hi)
    print(f"M [{lo:4d},{hi:4d}): feeds {m.sum():5d}  diff {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f}  level {nb[m].mean():.4f}")
print(f"all: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}")
sl = np.corrcoef(np.log(ln), d)[0, 1]
print(f"corr(log M, diff) {sl:+.4f}  (z = {sl * np.sqrt(len(d)):.2f})")
