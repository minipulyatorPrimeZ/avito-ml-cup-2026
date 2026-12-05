"""19.11: ансамбли из сетей с каналом будущего после 088f/088j/089/089a. val (дни 16/18), парно к eq_L4s / eq_L4e."""
import runpy

import numpy as np
import pandas as pd

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
P8 = ["nn_pair12_lead_s49", "nn_pair12_lead_s52"]
P12 = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57"]
PA = ["nn_pair12_lead_e12_all_s61"]
T = ["nn_cv_lead_s50", "nn_cv_lead_s54"]
T3 = T + ["nn_cv_lead_do05_s56"]
TA = ["nn_cv_lead_all_s62"]
S2 = ["tr_stack5"] * 2
C = {
    "L4s (s49 s52 s50 s54 + 2·стек)": P8 + T + S2,
    "L4e (s49 s55 s50 s54)": ["nn_pair12_lead_s49", "nn_pair12_lead_e12_s55"] + T,
    "L4f (s55 s57 s50 s54)": P12 + T,
    "L4fs (L4f + 2·стек)": P12 + T + S2,
    "L6 (s55 s57 s61 | s50 s54 s62)": P12 + PA + T + TA,
    "L6s (L6 + 2·стек)": P12 + PA + T + TA + S2,
    "L7 (+ s56)": P12 + PA + T3 + TA,
    "L7s (L7 + 2·стек)": P12 + PA + T3 + TA + S2,
    "L7s3 (L7 + 3·стек)": P12 + PA + T3 + TA + S2 + ["tr_stack5"],
    "L8 (+ s49)": P12 + PA + ["nn_pair12_lead_s49"] + T3 + TA,
}
for r in P12 + PA + T3 + TA:
    f, v = nd(r)
    print(f"  {r:32s} val {v.mean():.5f}", flush=True)
base = None
for k, lst in C.items():
    f, v = nd("+".join(lst))
    s = pd.Series(v, index=f)
    if base is None:
        base = s
        print(f"{k:34s} val {s.mean():.5f}", flush=True)
        continue
    d = (s - base.reindex(s.index)).values
    day = np.array([dmap[int(x)] for x in s.index])
    print(f"{k:34s} val {s.mean():.5f}  к L4s {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f})", flush=True)
