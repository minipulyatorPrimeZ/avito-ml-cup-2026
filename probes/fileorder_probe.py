"""Зависит ли клик в val от индекса кандидата внутри списка файла (если файл хранит порядок показа, кривая просмотра будет видна)."""
import sys
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
D = r"D:\avitoTech\competition\competition"
for split in ("val", "train"):
    idx, y, rel = [], [], []
    for k, f in enumerate(parts(D, split)):
        if split == "train" and k % 16:
            continue
        cols = ["item_id", "target"] + (["pos"] if split == "train" else [])
        t = pq.read_table(f, columns=cols)
        off = t.column("item_id").combine_chunks().offsets.to_numpy()
        n = np.diff(off)
        i = np.arange(off[-1]) - np.repeat(off[:-1], n)
        idx.append(i); y.append(t.column("target").combine_chunks().flatten().to_numpy() > 0)
        rel.append(i / np.repeat(np.maximum(n - 1, 1), n))
        if split == "train":
            p = t.column("pos").combine_chunks().flatten().to_numpy()
            print(f"  train файл {k}: corr(индекс, pos) {np.corrcoef(i, p)[0, 1]:.3f}", flush=True)
            break
    i = np.concatenate(idx); yy = np.concatenate(y); r = np.concatenate(rel)
    print(split, "CTR по индексу в списке:")
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 60), (60, 100), (100, 400)):
        m = (i >= lo) & (i < hi)
        print(f"  [{lo},{hi}) CTR {yy[m].mean():.4f} n {m.sum()}")
    print(split, "CTR по относительному индексу (децили):", " ".join(f"{yy[(r >= a) & (r < a + 0.1 + 1e-9)].mean():.4f}" for a in np.arange(0, 1, 0.1)))
