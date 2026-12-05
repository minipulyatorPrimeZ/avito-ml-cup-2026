"""Есть ли внутри случайной ленты train (q > 0.9) зависимость клика от позиции показа pos — или спад CTR по абсолютной позиции
(2.7% → 1.0%) — эффект состава (длинные ленты дают большие позиции и меньший CTR), как у индекса в файлах val?
Смотрим CTR по pos в полосах длины ленты L и по относительной позиции pos/(L−1); отдельно последняя позиция (лента обрезана у последнего клика)."""
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
rq = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(rq["feed_id"].tolist(), rq["q"].tolist()))
P, Y, L, LAST = [], [], [], []
for k, f in enumerate(parts(D, "train")):
    if k % 8:
        continue
    t = pq.read_table(f, columns=["feed_id", "item_id", "target", "pos"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    n = np.diff(off)
    q = np.array([qmap.get(int(x), 0.0) for x in t.column("feed_id").to_numpy()])
    keep = np.repeat(q > 0.9, n)
    pos = t.column("pos").combine_chunks().flatten().to_numpy()
    y = t.column("target").combine_chunks().flatten().to_numpy() > 0
    ln = np.repeat(n, n)
    mx = np.repeat(np.maximum.reduceat(pos, off[:-1]) if len(off) > 1 else pos, n)
    P.append(pos[keep]); Y.append(y[keep]); L.append(ln[keep]); LAST.append((pos == mx)[keep])
P, Y, L, LAST = (np.concatenate(a) for a in (P, Y, L, LAST))
print(f"строк случайных лент {len(P)}, CTR {Y.mean():.4f}, CTR последней позиции {Y[LAST].mean():.3f}, прочих {Y[~LAST].mean():.4f}", flush=True)
print("CTR по абсолютной pos (все):", " ".join(f"{lo}-{hi}:{Y[(P >= lo) & (P < hi)].mean():.4f}" for lo, hi in ((0, 1), (1, 5), (5, 20), (20, 50), (50, 100), (100, 200), (200, 999))))
for lo, hi in ((20, 40), (40, 80), (80, 160), (160, 400)):
    m = (L >= lo) & (L < hi)
    r = P[m] / np.maximum(L[m] - 1, 1)
    yy, last = Y[m], LAST[m]
    dec = [yy[(r >= a) & (r < a + 0.1 + 1e-9) & ~last].mean() for a in np.arange(0, 1, 0.1)]
    print(f"L {lo}–{hi} (строк {m.sum()}): без последней позиции, CTR по децилям pos/(L−1): " + " ".join(f"{x:.4f}" for x in dec)
          + f" | последняя {yy[last].mean():.3f}", flush=True)
