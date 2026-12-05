"""25.11: перебор составов ансамбля на val (равные веса z-score) — новые члены (s75 d256, s79 / s80 Muon+KD, s78 KD, s67 трансф. 512) против eq_L8b."""
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = "D:/avitoTech/competition/runs/"
M = {"p55": "nn_pair12_lead_e12_s55", "p57": "nn_pair12_lead_e12_s57", "p61": "nn_pair12_lead_e12_all_s61", "p64": "nn_pair12_lead_e16_s64",
     "p69": "nn_pair12_lead_e16_s69", "p75": "nn_pair12_lead_d256_e12_s75", "p78": "nn_pair12_lead_kd_e12_s78", "p79": "nn_pair12_lead_mkd_e12_s79",
     "t50": "nn_cv_lead_s50", "t54": "nn_cv_lead_s54", "t56": "nn_cv_lead_do05_s56", "t62": "nn_cv_lead_all_s62", "t67": "nn_cv_lead_all_s67", "t80": "nn_cv_lead_mkd_s80"}
Z, base = {}, None
for k, n in M.items():
    t = pq.read_table(R + n + "/val_pred.parquet", columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    if base is None:
        base = t
    assert (t.item_id.values == base.item_id.values).all()
    g = t.groupby("feed_id")["score"]
    Z[k] = ((t.score - g.transform("mean")) / (g.transform("std") + 1e-9)).values
fid, y = base.feed_id.values, base.target.values
day = None


def ev(keys):
    _, r = ndcg_per_feed(fid, sum(Z[k] for k in keys), y)
    return r


ref = ev(["p55", "p57", "p61", "p64", "t50", "t54", "t56", "t62"])
for k in M:
    print(f"{k} {ev([k]).mean():.5f}", end="  ")
print()
C = {
    "L8b": ["p55", "p57", "p61", "p64", "t50", "t54", "t56", "t62"],
    "L8b-t54+t80": ["p55", "p57", "p61", "p64", "t50", "t80", "t56", "t62"],
    "L8b-t54+t80-p55+p75": ["p75", "p57", "p61", "p64", "t50", "t80", "t56", "t62"],
    "L8b-t54+t80-p55+p75-p57+p69": ["p75", "p69", "p61", "p64", "t50", "t80", "t56", "t62"],
    "L8b+t80+p75": ["p55", "p57", "p61", "p64", "t50", "t54", "t56", "t62", "t80", "p75"],
    "L8b+t80x2+p75": ["p55", "p57", "p61", "p64", "t50", "t54", "t56", "t62", "t80", "t80", "p75"],
    "N8: p75 p69 p64 p61 | t80 t62 t56 t67": ["p75", "p69", "p64", "p61", "t80", "t62", "t56", "t67"],
    "N8b: p75 p79 p64 p69 | t80 t62 t56 t50": ["p75", "p79", "p64", "p69", "t80", "t62", "t56", "t50"],
    "N10: p75 p79 p64 p69 p61 | t80 t80 t62 t56 t50": ["p75", "p79", "p64", "p69", "p61", "t80", "t80", "t62", "t56", "t50"],
}
for name, ks in C.items():
    r = ev(ks)
    d = r - ref
    print(f"{name:42s} {r.mean():.5f}  к L8b {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}")
