"""Кандидаты финального состава с сетями-башнями (15.11): val, дни, под test, позитив знакомый/холодный — против eq6_f32 и eq6 + 2·стек5."""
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


def ser(lst):
    f, v = nd("+".join(lst))
    return pd.Series(v, index=f)


S5 = ["tr_stack5"] * 2
E6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
T1 = ["nn_cv_e12s4_f32"] * 2 + ["nn_cv_imlp_s46"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_imlp_s45"]
T2 = ["nn_cv_e12s4_f32"] * 2 + ["nn_cv_imlp_s46"] * 2 + ["nn_pair12_imlp_s45"] * 2 + ["nn_pair12_s36_f32", "nn_pair24_s38_f32"]
TA = (["nn_cv_e12s4_f32", "nn_cv_imlp_s46", "nn_cv_all_s43"] * 5 +
      ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_imlp_s45", "nn_pair12_all_s44"] * 3)
N4S = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37"] + S5
base = ser(E6)
bases = ser(E6 + S5)
f = base.index
p = np.array([pc[int(x)] for x in f])
c3 = np.array([cs_val[int(x)] for x in f])
day = np.array([dmap[int(x)] for x in f])
w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(c3, edges) - 1, 0, len(hv) - 1)]


def rep(nm, s, ref, refnm):
    d = (s - ref).values
    dw = (d * w).sum() / w.sum()
    sw = (s.values * w).sum() / w.sum()
    print(f"  {nm:34s} val {s.mean():.5f} (под test {sw:.5f}) | к {refnm} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} "
          f"(д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f}) | под test {dw:+.4f} | знак. {d[p == 0].mean():+.4f}, хол. {d[p > 0].mean():+.4f}", flush=True)


print("без стека, к eq6_f32:")
rep("eq6_f32", base, base, "eq6")
for nm, lst in (("T1 (e12s3→s46, s39→s45)", T1), ("T2 (башни ×2: s46, s45)", T2), ("TA (+сети на всех файлах)", TA)):
    rep(nm, ser(lst), base, "eq6")
print("со стеком (2·tr_stack5), к eq6 + 2·стек5:")
rep("eq6 + 2·стек5", bases, bases, "eq6s")
rep("eq_n4s (паблик 0.38695)", ser(N4S), bases, "eq6s")
for nm, lst, k in (("T1 + 2·стек5", T1, 1), ("T2 + 2·стек5", T2, 1), ("TA + стек (доля 0.21)", TA, 4)):
    rep(nm, ser(lst + S5 * k), bases, "eq6s")
