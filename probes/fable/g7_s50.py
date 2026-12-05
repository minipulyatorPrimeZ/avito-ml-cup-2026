import sys, glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
C = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_rows.npz"); nets = [n.replace("nn_", "") for n in C["nets"]]; Z = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_z.npy", mmap_mode="r")
feed, item, fidx, q, ts = C["feed"], C["item"], C["fidx"], C["q"], C["ts"]; N = len(feed)
s = np.zeros(N); R = r"D:\avitoTech\competition\runs\nn_cv_lead_s50\oof_train"
for fi, f in enumerate(sorted(glob.glob(R + r"\*.parquet"))):
    t = pq.read_table(f); m = np.flatnonzero(fidx == fi); fo = t.column("feed_id").to_numpy(); oo = np.argsort(fo, kind="stable"); orow = m[np.argsort(feed[m], kind="stable")]
    assert (item[orow] == t.column("item_id").to_numpy()[oo]).all(); s[orow] = t.column("score").to_numpy()[oo]
st = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]; ln = np.diff(np.r_[st, N]); gid = np.repeat(np.arange(len(st)), ln)
mu = np.bincount(gid, s)/ln; sd = np.sqrt(np.maximum(np.bincount(gid, s*s)/ln - mu*mu, 0)); zs50 = (s - mu[gid])/(sd[gid] + 1e-9)
m = q > 0.9; fm, ym = feed[m], C["y"][m]; day = ((ts + 3*3600)//86400 - 20702)[m]
z = {k: np.asarray(Z[:, i])[m] for i, k in enumerate(nets)}; z["L50"] = zs50[m].astype(np.float32)
def nd(x): f, v = ndcg_per_feed(fm, x, ym); return pd.Series(v, index=f)
dayf = pd.Series(day, index=fm).groupby(level=0).first().reindex(nd(z["L50"]).index).values
def E(spec):
    if not isinstance(spec, dict): spec = {k: 1 for k in spec}
    return nd(sum(w*z[k] for k, w in spec.items())/sum(spec.values()))
def rep(la, a, b):
    x = (E(a) - E(b)).values; s_ = f"  {la:52s} {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f} |"
    for lo, hi in ((0, 4), (5, 8), (11, 13)):
        k = (dayf >= lo) & (dayf <= hi); s_ += f" д{lo}-{hi} {x[k].mean():+.4f}±{x[k].std()/np.sqrt(k.sum()):.4f}"
    print(s_)
L, P1, P2, T1, T2 = "pair12_lead_s49", "pair12_imlp_s45", "pair12_imlp_s47", "cv_imlp_s46", "cv_imlp_s48"; T4 = [P1, P2, T1, T2]
print("L50 один:", round(E(["L50"]).mean(), 5), " T1", round(E([T1]).mean(), 5), " T2", round(E([T2]).mean(), 5))
rep("трансформер: L50 − (T1+T2)", ["L50"], [T1, T2]); rep("L50 − T1", ["L50"], [T1]); rep("L50 − T2", ["L50"], [T2])
rep("L49+L50 − (P1+T1)", [L, "L50"], [P1, T1]); rep("L49+L50 − (P2+T2)", [L, "L50"], [P2, T2]); rep("L49+L50 − T4", [L, "L50"], T4)
rep("L49+L50+T4 − T4 (доля 1/3)", [L, "L50"] + T4, T4); rep("2·(L49+L50)+T4 − T4 (доля 1/2)", {L: 2, "L50": 2, P1: 1, P2: 1, T1: 1, T2: 1}, T4)
rep("L49+L50+T4 − (L49+L50)", [L, "L50"] + T4, [L, "L50"]); rep("2·(L49+L50)+T4 − (L49+L50)", {L: 2, "L50": 2, P1: 1, P2: 1, T1: 1, T2: 1}, [L, "L50"])
rep("4·(L49+L50)+T4 − (L49+L50) (доля 2/3)", {L: 4, "L50": 4, P1: 1, P2: 1, T1: 1, T2: 1}, [L, "L50"])
rep("L49+L50+T1 − (L49+L50)", [L, "L50", T1], [L, "L50"]); rep("L49+L50+P1 − (L49+L50)", [L, "L50", P1], [L, "L50"])
rep("L49+L50 − L49", [L, "L50"], [L]); rep("P1+T1 − P1 (контроль: 2-е семейство без канала)", [P1, T1], [P1])
