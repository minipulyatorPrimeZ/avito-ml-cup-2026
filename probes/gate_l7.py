"""19.11: H08 на L7 — добавка сетей без канала (T4 башни) на аналоге 29.09 (val «свой день»)."""
import runpy
import numpy as np
import pandas as pd
g = runpy.run_path("gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
L7 = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
T4 = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47", "nn_cv_imlp_s46", "nn_cv_imlp_s48"]
def ser(l):
    f, v = nd("+".join(l)); return pd.Series(v, index=f)
b = ser(L7)
print(f"L7 {b.mean():.5f}")
for nm, l in (("L7 + T4", L7 + T4), ("L7 + T4 pair", L7 + T4[:2]), ("L7 + T4 трансф.", L7 + T4[2:]), ("L7 + 2·стек5", L7 + ["tr_stack5"] * 2)):
    s = ser(l); d = (s - b.reindex(s.index)).values; day = np.array([dmap[int(x)] for x in s.index])
    print(f"  {nm:18s} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f})", flush=True)
