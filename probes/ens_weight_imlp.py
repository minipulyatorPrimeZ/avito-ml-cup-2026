"""Прикидка до обучения новых сидов: eq6_f32 с разным весом pair-сети с башней (s45), по холодному/знакомому позитиву, дни, под test."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
CV = Path(r"D:\avitoTech\feats\covis_nn")
pc = {}
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "target"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    y = t.column("target").combine_chunks().flatten().to_numpy() > 0
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2].astype(np.float32) == 0
    for r, fid in enumerate(t.column("feed_id").to_numpy()):
        yy = y[off[r]:off[r + 1]]
        pc[int(fid)] = cold[off[r]:off[r + 1]][yy].mean() if yy.any() else np.nan


def ser(spec):
    f, v = nd(spec)
    return pd.Series(v, index=f)


TR = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2
PA = ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
N = "nn_pair12_imlp_s45"
e6 = ser("+".join(TR + PA))
f = e6.index
p = np.array([pc[int(x)] for x in f])
c3 = np.array([cs_val[int(x)] for x in f])
day = np.array([dmap[int(x)] for x in f])
w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(c3, edges) - 1, 0, len(hv) - 1)]


def rep(nm, s):
    d = (s - e6).values
    dw = (d * w).sum() / w.sum()
    print(f"  {nm:40s} {s.mean():.5f} | к eq6 {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f}) "
          f"| под test {dw:+.4f} | знак. {d[p == 0].mean():+.4f}, хол. {d[p > 0].mean():+.4f}", flush=True)


print(f"  eq6_f32 {e6.mean():.5f}")
for k in (1, 2, 3, 4):
    rep(f"eq6 + {k}·s45", ser("+".join(TR + PA + [N] * k)))
rep("2 трансф.×2 + 4·s45 (вместо 4 pair)", ser("+".join(TR + [N] * 4)))
rep("2 трансф.×2 + 2·s45 + s36 + s37", ser("+".join(TR + [N] * 2 + PA[:2])))
