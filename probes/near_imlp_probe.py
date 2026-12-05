"""Ближние сети с башней (--item-mlp, fp32-sim): nn_pair12_imlp_s45 против pair 8+4 (s36/s37/s39 _f32), nn_cv_imlp_s46 против e12s3/e12s4 _f32.
Одиночные парно (дни, под test, холодный позитив P3), затем ансамбль eq6_f32 с заменой членов и с добавкой; eq_n4s-подобный вариант со стеком."""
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

R = Path(r"D:\avitoTech\competition\runs")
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


def report(nm, d):
    f = d.index
    d = d.values
    c3 = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    p = np.array([pc[int(x)] for x in f])
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(c3, edges) - 1, 0, len(hv) - 1)]
    dw = (d * w).sum() / w.sum()
    sw = np.sqrt(((w * (d - dw)) ** 2).sum()) / w.sum()
    pw, pcd = d[p == 0], d[p > 0]
    print(f"  {nm:44s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | д16 {d[day == 16].mean():+.4f} д18 {d[day == 18].mean():+.4f} | "
          f"под test {dw:+.4f} ± {sw:.4f} | поз. знак. {pw.mean():+.4f}, хол. {pcd.mean():+.4f}", flush=True)


PAIR = ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair12_s39_f32"]
TR = ["nn_cv_e12s3_f32", "nn_cv_e12s4_f32"]
EQ6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
NP, NT = "nn_pair12_imlp_s45", "nn_cv_imlp_s46"
have = {r: (R / r / "val_pred.parquet").exists() for r in (NP, NT)}
V = {r: ser(r) for r in PAIR + TR + [r for r in (NP, NT) if have[r]]}
for r, v in V.items():
    print(f"  {r:22s} val {v.mean():.5f}", flush=True)
print("\nодиночные:")
if have[NP]:
    for b in PAIR:
        report(f"{NP} − {b}", V[NP] - V[b])
    report(f"{NP} − среднее 3 pair", V[NP] - sum(V[b] for b in PAIR) / 3)
if have[NT]:
    for b in TR:
        report(f"{NT} − {b}", V[NT] - V[b])
    report(f"{NT} − среднее 2 трансф.", V[NT] - sum(V[b] for b in TR) / 2)

print("\nансамбли (z-сумма):")
e6 = ser("+".join(EQ6))
print(f"  eq6_f32 {e6.mean():.5f}", flush=True)
if have[NP]:
    for b in PAIR:
        sub = [NP if x == b else x for x in EQ6]
        report(f"eq6: {b} → {NP}", ser("+".join(sub)) - e6)
    report(f"eq6 + {NP}", ser("+".join(EQ6 + [NP])) - e6)
if have[NT]:
    for b in TR:
        sub = [NT if x == b else x for x in EQ6]
        report(f"eq6: {b} ×2 → {NT} ×2", ser("+".join(sub)) - e6)
if have[NP] and have[NT]:
    sub = [NT if x == "nn_cv_e12s4_f32" else (NP if x == "nn_pair12_s39_f32" else x) for x in EQ6]
    report("eq6: e12s4→cv_imlp, s39→pair_imlp", ser("+".join(sub)) - e6)
    e6s = EQ6 + ["tr_stack5"] * 2
    sub_s = sub + ["tr_stack5"] * 2
    report("то же со стеком (2·стек5) против eq6 + 2·стек5", ser("+".join(sub_s)) - ser("+".join(e6s)))
