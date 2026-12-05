import sys
import numpy as np, pandas as pd
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs"
m = np.load(r"D:\avitoTech\val2\meta.npz")
q = pd.Series(m["q"], index=m["feed_id"])
def z(run):
    t = pd.read_parquet(rf"{R}\{run}\val2_pred.parquet").sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
    g = t.groupby("feed_id").score
    t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    return t
T = [z(r) for r in ("far_f32", "far_f32_s22", "far_f32_s23")]
S = [z(r) for r in ("far_kd", "far_kd_s22")]
def nd(ts):
    s = sum(t.z.fillna(0).values for t in ts)
    f, v = ndcg_per_feed(ts[0].feed_id.values, s, ts[0].target.values)
    return pd.Series(v, index=f)
for nm, ts in (("учитель (3 сида базы)", T), ("ансамбль 2 учеников", S), ("учитель + 2 ученика", T + S)):
    v = nd(ts)
    print(f"val2 {nm:24s} все {v.mean():.5f} q>0.9 {v[q.reindex(v.index).values > 0.9].mean():.5f}")
