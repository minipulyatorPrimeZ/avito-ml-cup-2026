"""Где ансамбль выигрывает у одиночных сетей: eq6_f32 − среднее одиночных членов (и 4 pair − среднее pair) по позитиву холодный/знакомый (P3).
Если выигрыш ансамбля сосредоточен на холодных позитивах — башня (тоже выигрывает на холодных) с ансамблем взаимозаменяема."""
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
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2].astype(np.float32) == 0
    for r, fid in enumerate(t.column("feed_id").to_numpy()):
        yy = y[off[r]:off[r + 1]]
        pc[int(fid)] = cold[off[r]:off[r + 1]][yy].mean() if yy.any() else np.nan


def ser(spec):
    f, v = nd(spec)
    return pd.Series(v, index=f)


PA = ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
TR = ["nn_cv_e12s3_f32", "nn_cv_e12s4_f32"]
S = {r: ser(r) for r in PA + TR + ["nn_pair12_imlp_s45"]}
p = np.array([pc[int(x)] for x in S[PA[0]].index])


def rep(nm, d):
    d = d.values
    w, c = d[p == 0], d[p > 0]
    print(f"  {nm:42s} все {d.mean():+.4f} | позитив знакомый {w.mean():+.4f} ± {w.std() / np.sqrt(len(w)):.4f} (n {len(w)}) | "
          f"холодный {c.mean():+.4f} ± {c.std() / np.sqrt(len(c)):.4f} (n {len(c)})", flush=True)


rep("4 pair (ансамбль) − среднее 4 pair", ser("+".join(PA)) - sum(S[r] for r in PA) / 4)
rep("2 трансф. (ансамбль) − среднее 2", ser("+".join(TR)) - sum(S[r] for r in TR) / 2)
rep("eq6 − среднее 6 одиночных", ser("+".join(TR * 2 + PA)) - sum(S[r] for r in PA + TR) / 6)
rep("pair_imlp_s45 − среднее 4 pair", S["nn_pair12_imlp_s45"] - sum(S[r] for r in PA) / 4)
rep("4 pair (ансамбль) − pair_imlp_s45", ser("+".join(PA)) - S["nn_pair12_imlp_s45"])
