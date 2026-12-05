"""Разбор --item-mlp (нелинейная башня содержания товара): far_imlp (s21), far_imlp_s22 против сидов базы far_f32 (s21, s22, s23).
Дальний val: парно по сиду, среднее 2 сидов против среднего 3 сидов базы (по лентам), дни 16/18, терцили доли холодных (P2 — индекс дальних сетей),
val под test (веса по доле холодных P3, как gap_probe). val2 q > 0.9 — если есть val2_pred.parquet у обеих сетей."""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht, cold_share = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"], g["cold_share"]
cs2 = cold_share("val", "x2")
R = Path(r"D:\avitoTech\competition\runs")
BASE = ["far_f32", "far_f32_s22", "far_f32_s23"]
NEW = ["far_imlp", "far_imlp_s22", "far_imlp_s23"]
V = {}
for r in BASE + NEW:
    f, v = nd(r)
    V[r] = pd.Series(v, index=f)
    print(f"  {r:14s} val {v.mean():.5f}", flush=True)
f = V[BASE[0]].index


def report(nm, d):
    d = d.reindex(f).values
    c2 = np.array([cs2[int(x)] for x in f])
    c3 = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    q = np.quantile(c2, [1 / 3, 2 / 3])
    terc = [d[(c2 > lo) & (c2 <= hi)].mean() for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 2))]
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(c3, edges) - 1, 0, len(hv) - 1)]
    dw = (d * w).sum() / w.sum()
    sw = np.sqrt(((w * (d - dw)) ** 2).sum()) / w.sum()
    print(f"  {nm:34s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | д16 {d[day == 16].mean():+.4f} д18 {d[day == 18].mean():+.4f} | "
          f"холодные (P2) {terc[0]:+.4f} / {terc[1]:+.4f} / {terc[2]:+.4f} | под test {dw:+.4f} ± {sw:.4f}", flush=True)


print("\nдальний val:")
report("imlp s21 − far_f32 s21", V["far_imlp"] - V["far_f32"])
if "far_imlp_s22" in V:
    report("imlp s22 − far_f32 s22", V["far_imlp_s22"] - V["far_f32_s22"])
mb = sum(V[r] for r in BASE) / len(BASE)
mn = sum(V[r] for r in NEW) / len(NEW)
report("imlp s23 − far_f32 s23", V["far_imlp_s23"] - V["far_f32_s23"])
report("среднее imlp (3) − среднее базы (3)", mn - mb)
report("контроль: s22 − s21 базы", V["far_f32_s22"] - V["far_f32"])

v2 = {}
for r in BASE + NEW:
    p = R / r / "val2_pred.parquet"
    if p.exists():
        t = pd.read_parquet(p)
        v2[r] = t
if all(r in v2 for r in BASE + NEW):
    import sys
    sys.path.insert(0, r"D:\avitoTech\competition")
    from common import ndcg_per_feed
    import pyarrow.parquet as pq
    q = np.load(r"D:\avitoTech\competition\feats\rnd.npz") if Path(r"D:\avitoTech\competition\feats\rnd.npz").exists() else None
    S = {}
    for r, t in v2.items():
        t = t.sort_values(["feed_id", "item_id"]).reset_index(drop=True)
        ff, vv = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
        S[r] = pd.Series(vv, index=ff)
    qf = pd.read_parquet(r"D:\avitoTech\val2\q.parquet") if Path(r"D:\avitoTech\val2\q.parquet").exists() else None
    print("\nval2 (все ленты):", {r: round(S[r].mean(), 5) for r in S})
    d = sum(S[r] for r in NEW) / len(NEW) - sum(S[r] for r in BASE) / len(BASE)
    print(f"  среднее imlp − среднее базы, val2 все: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
else:
    print("\nval2: нет val2_pred у", [r for r in BASE + NEW if r not in v2])
