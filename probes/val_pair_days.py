"""Парная разница NDCG на val по лентам, всего и по дням 16 / 18: python val_pair_days.py A B (runs/<имя>/val_pred.parquet)."""
import sys
from pathlib import Path
import glob

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")


def rd(n):
    t = pq.read_table(R / n / "val_pred.parquet", columns=["feed_id", "item_id", "target", "score"])
    f = t.column("feed_id").to_numpy().astype(np.int64); k = (f << 32) | t.column("item_id").to_numpy().astype(np.int64)
    o = np.argsort(k)
    return k[o], f[o], t.column("target").to_numpy()[o].astype(np.float64), t.column("score").to_numpy()[o].astype(np.float64)


ka, f, y, sa = rd(sys.argv[1]); kb, _, _, sb = rd(sys.argv[2]); assert np.array_equal(ka, kb)
fa, na = ndcg_per_feed(f, sa, y); fb, nb = ndcg_per_feed(f, sb, y)
fa = np.asarray(fa).astype(np.int64); assert np.array_equal(fa, np.asarray(fb).astype(np.int64))
d = np.asarray(na, np.float64) - np.asarray(nb, np.float64)
v = pq.read_table(sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")), columns=["feed_id", "timestamp"])
vf = v.column("feed_id").to_numpy().astype(np.int64); vd = (v.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
o = np.argsort(vf); day = vd[o][np.searchsorted(vf[o], fa)]
print(f"{sys.argv[1]} − {sys.argv[2]}: val {np.mean(na):.5f} / {np.mean(nb):.5f}, Δ {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}"
      + "".join(f"; д{dd} {d[day == dd].mean():+.5f} ± {d[day == dd].std(ddof=1) / np.sqrt((day == dd).sum()):.5f}" for dd in (16, 18)))
