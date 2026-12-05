"""19.11 вечер: ансамбли с s64 (pair 16 эп. с каналом). val (дни 16/18) парно к eq_L7; плюс аналог 29.09 с T2 (s46, s48)."""
import runpy

import numpy as np
import pandas as pd

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
P = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61"]
T = ["nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
S64 = ["nn_pair12_lead_e16_s64"]
T2 = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]
C = {
    "L7": P + T,
    "L8b (L7 + s64)": P + S64 + T,
    "L7-s55+s64": P[1:] + S64 + T,
    "L7-s61+s64": P[:2] + S64 + T,
    "L9 (L7 + 2·s64)": P + S64 * 2 + T,
    "L7 + T2 (аналог 29.09)": P + T + T2,
    "L8b + T2 (аналог 29.09)": P + S64 + T + T2,
}
base = None
for k, lst in C.items():
    f, v = nd("+".join(lst))
    s = pd.Series(v, index=f)
    if base is None:
        base = s
        print(f"{k:28s} val {s.mean():.5f}", flush=True)
        continue
    d = (s - base.reindex(s.index)).values
    day = np.array([dmap[int(x)] for x in s.index])
    print(f"{k:28s} val {s.mean():.5f}  к L7 {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (д16 {d[day == 16].mean():+.5f}, д18 {d[day == 18].mean():+.5f})", flush=True)
