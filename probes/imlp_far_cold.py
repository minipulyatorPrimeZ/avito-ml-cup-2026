"""Тот же разрез на дальнем val: позитив холодный (нет в индексе covis P2 = дни 0–8, как у дальних сетей) или знакомый.
Одиночные (среднее 3 − среднее 3) и ансамбли 3 сидов."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd = g["nd"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
CV = Path(r"D:\avitoTech\feats\covis_nn")
pc = {}
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "target"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    y = t.column("target").combine_chunks().flatten().to_numpy() > 0
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x2"][:, 2].astype(np.float32) == 0
    for r, fid in enumerate(t.column("feed_id").to_numpy()):
        yy = y[off[r]:off[r + 1]]
        pc[int(fid)] = cold[off[r]:off[r + 1]][yy].mean() if yy.any() else np.nan
B = ["far_f32", "far_f32_s22", "far_f32_s23"]
I = ["far_imlp", "far_imlp_s22", "far_imlp_s23"]


def ser(spec):
    f, v = nd(spec)
    return pd.Series(v, index=f)


for nm, d in (("одиночные: среднее 3 − среднее 3", sum(ser(r) for r in I) / 3 - sum(ser(r) for r in B) / 3),
              ("ансамбли: 3 imlp − 3 базы", ser("+".join(I)) - ser("+".join(B)))):
    p = np.array([pc[int(x)] for x in d.index])
    w, c = d.values[p == 0], d.values[p > 0]
    print(f"дальний val, {nm}: позитив знакомый {w.mean():+.4f} ± {w.std() / np.sqrt(len(w)):.4f} (n {len(w)}), "
          f"позитив холодный {c.mean():+.4f} ± {c.std() / np.sqrt(len(c)):.4f} (n {len(c)})", flush=True)
