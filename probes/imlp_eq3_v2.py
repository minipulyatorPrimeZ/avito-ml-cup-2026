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
B = [z(r) for r in ("far_f32", "far_f32_s22", "far_f32_s23")]
I = [z(r) for r in ("far_imlp", "far_imlp_s22", "far_imlp_s23")]
def nd(ts):
    s = sum(t.z.fillna(0).values for t in ts)
    f, v = ndcg_per_feed(ts[0].feed_id.values, s, ts[0].target.values)
    return pd.Series(v, index=f)
vb, vi, va = nd(B), nd(I), nd(B + I)
qq = q.reindex(vb.index).values > 0.9
for nm, v in (("3 базы", vb), ("3 imlp", vi), ("все 6", va)):
    print(f"val2 {nm:8s} все {v.mean():.5f} q>0.9 {v[qq].mean():.5f}")
d = (vi - vb).values
print(f"3 imlp − 3 базы: все {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | q>0.9 {d[qq].mean():+.4f} ± {d[qq].std() / np.sqrt(qq.sum()):.4f}")
