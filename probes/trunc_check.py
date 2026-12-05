"""22.11: проверка утверждения агента охоты: обрезана ли лента train у последнего клика (по pos)."""
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

z = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
tr = parts(r"D:\avitoTech\competition\competition", "train")
gaps = {"ranker": [], "random": []}
contig = []
for f in tr[1:512:64]:
    t = pq.read_table(f, columns=["feed_id", "pos", "target"])
    fid = t.column("feed_id").to_numpy()
    P = t.column("pos").to_pylist()
    Y = t.column("target").to_pylist()
    for i in range(len(fid)):
        p = np.asarray(P[i]); y = np.asarray(Y[i])
        if y.sum() == 0:
            continue
        contig.append(p.max() - p.min() + 1 == len(p))
        g = int((p > p[y > 0].max()).sum())
        gaps["random" if qmap.get(int(fid[i]), 0.0) > 0.9 else "ranker"].append(g)
print(f"pos сплошной (max - min + 1 == M): {np.mean(contig):.3f} из {len(contig):,} лент с кликом")
for k, g in gaps.items():
    g = np.asarray(g)
    print(f"{k}: лент {len(g):,}; разрыв от последнего клика до конца: 0 — {np.mean(g == 0):.3f}, 1 — {np.mean(g == 1):.3f}, 2–5 — {np.mean((g >= 2) & (g <= 5)):.3f}, "
          f">5 — {np.mean(g > 5):.3f}; медиана {np.median(g):.0f}")
