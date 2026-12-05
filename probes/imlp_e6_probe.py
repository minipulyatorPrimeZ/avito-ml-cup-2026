"""6 эпох: far_imlp_e6 (s21), far_imlp_e6_s22 против far_f32_e6, far_f32_e6_s22. Дальний val: парно по сиду, среднее 2 − среднее 2,
ансамбль 2 − ансамбль 2; дни; терцили холодных (P2); под test; разрез по холодному позитиву."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht, cold_share = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"], g["cold_share"]
cs2 = cold_share("val", "x2")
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

B = ["far_f32_e6", "far_f32_e6_s22"]
I = ["far_imlp_e6", "far_imlp_e6_s22"]


def ser(spec):
    f, v = nd(spec)
    return pd.Series(v, index=f)


V = {r: ser(r) for r in B + I}
for r in B + I:
    print(f"  {r:16s} val {V[r].mean():.5f}", flush=True)
f = V[B[0]].index


def report(nm, d):
    d = d.reindex(f).values
    c2 = np.array([cs2[int(x)] for x in f])
    c3 = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    p = np.array([pc[int(x)] for x in f])
    q = np.quantile(c2, [1 / 3, 2 / 3])
    terc = [d[(c2 > lo) & (c2 <= hi)].mean() for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 2))]
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(c3, edges) - 1, 0, len(hv) - 1)]
    dw = (d * w).sum() / w.sum()
    sw = np.sqrt(((w * (d - dw)) ** 2).sum()) / w.sum()
    pw, pcd = d[p == 0], d[p > 0]
    print(f"  {nm:30s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | д16 {d[day == 16].mean():+.4f} д18 {d[day == 18].mean():+.4f} | "
          f"хол. терцили {terc[0]:+.4f}/{terc[1]:+.4f}/{terc[2]:+.4f} | под test {dw:+.4f} ± {sw:.4f} | "
          f"поз. знак. {pw.mean():+.4f} ± {pw.std() / np.sqrt(len(pw)):.4f}, хол. {pcd.mean():+.4f} ± {pcd.std() / np.sqrt(len(pcd)):.4f}", flush=True)


print("\nдальний val, 6 эпох:")
report("imlp s21 − база s21", V[I[0]] - V[B[0]])
report("imlp s22 − база s22", V[I[1]] - V[B[1]])
report("среднее 2 − среднее 2", (V[I[0]] + V[I[1]]) / 2 - (V[B[0]] + V[B[1]]) / 2)
eb, ei = ser("+".join(B)), ser("+".join(I))
print(f"  ансамбли: база {eb.mean():.5f}, башня {ei.mean():.5f}")
report("ансамбль 2 − ансамбль 2", ei - eb)
report("контроль: база s22 − s21", V[B[1]] - V[B[0]])
ea = ser("+".join(B + I))
print(f"  все 4 вместе {ea.mean():.5f}")
