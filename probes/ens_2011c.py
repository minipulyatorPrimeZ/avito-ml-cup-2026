"""20.11 вечер: ансамбли с s65 (трансформер GELU с каналом). val (дни 16/18) парно к eq_L8b."""
import runpy

import numpy as np
import pandas as pd

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
P = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_s64"]
T = ["nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
G = ["nn_cv_lead_gelu_s65"]
C = {
    "L8b": P + T,
    "L9g (L8b + s65)": P + T + G,
    "L8b-s54+s65": P + [t for t in T if t != "nn_cv_lead_s54"] + G,
    "L9g2 (L8b + 2·s65)": P + T + G * 2,
}
base = None
for k, lst in C.items():
    f, v = nd("+".join(lst))
    s = pd.Series(v, index=f)
    if base is None:
        base = s
        print(f"{k:24s} val {s.mean():.5f}", flush=True)
        continue
    d = (s - base.reindex(s.index)).values
    day = np.array([dmap[int(x)] for x in s.index])
    print(f"{k:24s} val {s.mean():.5f}  к L8b {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (д16 {d[day == 16].mean():+.5f}, д18 {d[day == 18].mean():+.5f})", flush=True)
