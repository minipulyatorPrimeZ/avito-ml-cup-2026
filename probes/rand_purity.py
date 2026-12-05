"""Чистота «случайных» лент train: CTR по относительному месту pos в ленте для q>=0.5 по корзинам длины.
У настоящих случайных лент CTR по позиции почти ровный (только кривая просмотра), у лент ранкера — резко падает."""
import sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
DATA = r"D:\avitoTech\competition\competition"
z = np.load(r"D:\avitoTech\feats\rnd.npz")
rows = []
for p in parts(DATA, "train")[::16][:16]:
    t = pq.read_table(p, columns=["feed_id", "pos", "target"])
    fid = t.column("feed_id").to_numpy()
    q = z["q"][np.searchsorted(z["feed_id"], fid)]
    pc, tc = t.column("pos").combine_chunks(), t.column("target").combine_chunks()
    ln = pc.value_lengths().to_numpy()
    pos, y = pc.values.to_numpy().astype(np.int64), tc.values.to_numpy()
    f = np.repeat(np.arange(len(fid)), ln)
    st = np.r_[0, np.cumsum(ln)[:-1]]
    rk = np.arange(len(pos)) - st[f]          # pos уже по возрастанию внутри ленты? проверим ниже
    rows.append((np.repeat(q, ln), np.repeat(ln, ln), pos, y, f + sum(len(r[0]) for r in rows) * 0))
Q = np.concatenate([r[0] for r in rows]); L = np.concatenate([r[1] for r in rows]); P = np.concatenate([r[2] for r in rows]); Y = np.concatenate([r[3] for r in rows])
for qlo, qhi, nm in ((0.9, 1.01, "q>0.9"), (0.5, 0.9, "q 0.5–0.9"), (0.0, 0.05, "q<0.05 (ранкер)")):
    print(f"\n{nm}:")
    for lo, hi in ((0, 30), (30, 60), (60, 150), (150, 400)):
        m = (Q >= qlo) & (Q < qhi) & (L >= lo) & (L < hi)
        if m.sum() < 1000:
            continue
        cells = []
        for a, b in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 100), (100, 400)):
            mm = m & (P >= a) & (P < b)
            if mm.sum() > 300:
                cells.append(f"pos {a}-{b - 1}: {Y[mm].mean():.4f}")
        print(f"  длина {lo}-{hi}: строк {int(m.sum()):,}; " + "; ".join(cells))
