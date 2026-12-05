# G3: состав ближнего ансамбля с каналом на OOF-судье (случайные ленты q>0.9 32 файлов)
import sys, numpy as np, pandas as pd
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
C = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_rows.npz"); nets = list(C["nets"]); Z = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_z.npy", mmap_mode="r")
q = C["q"]; m = q > 0.9
feed = C["feed"][m]; y = C["y"][m]; ts = C["ts"][m]; Zm = np.asarray(Z[m]); day = (ts + 3*3600)//86400 - 20702
z = {n.replace("nn_", ""): Zm[:, i] for i, n in enumerate(nets)}
def nd(s):
    f, v = ndcg_per_feed(feed, s, y); return pd.Series(v, index=f)
fday = pd.Series(day, index=feed).groupby(level=0).first()
n0 = nd(z["pair12_imlp_s45"]); dayf = fday.reindex(n0.index).values
print("лент", len(n0), "по дням", np.bincount(dayf))
def ens(spec):
    if isinstance(spec, (list, tuple)): spec = {k: 1 for k in spec}
    return nd(sum(w*z[k] for k, w in spec.items())/sum(spec.values()))
def rep(la, x):
    x = x.values; s = f"  {la:58s} {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f} |"
    for lo, hi in ((0, 4), (5, 6), (7, 8), (11, 13)):
        k = (dayf >= lo) & (dayf <= hi); s += f" д{lo}-{hi} {x[k].mean():+.4f}±{x[k].std()/np.sqrt(k.sum()):.4f}"
    print(s)
for k in z: print(f"  {k:18s} {nd(z[k]).mean():.5f}")
L, P1, P2, T1, T2 = "pair12_lead_s49", "pair12_imlp_s45", "pair12_imlp_s47", "cv_imlp_s46", "cv_imlp_s48"
NEW = ["cv_e12s2", "cv_e12s3", "cv_e12s4", "pair12_s36", "pair12_s37", "pair12_s39", "pair24_s34", "pair24_s38"]
rep("L − (P1+P2) [судья координатора]", ens([L]) - ens([P1, P2]))
rep("L − P1", ens([L]) - ens([P1])); rep("L − P2", ens([L]) - ens([P2])); rep("P1 − P2 (шум сида)", ens([P1]) - ens([P2]))
T4 = [P1, P2, T1, T2]
print("состав из 4 сетей с башней (2 pair + 2 трансформера):")
rep("заменить P1 на L: L+P2+T1+T2 − T4", ens([L, P2, T1, T2]) - ens(T4))
rep("заменить P2 на L", ens([L, P1, T1, T2]) - ens(T4))
rep("добавить L: T4+L − T4", ens(T4 + [L]) - ens(T4))
rep("добавить L с весом 2", ens({**{k: 1 for k in T4}, L: 2}) - ens(T4))
rep("добавить L с весом 4", ens({**{k: 1 for k in T4}, L: 4}) - ens(T4))
rep("только L+T1+T2 (pair = L×1) − T4", ens([L, T1, T2]) - ens(T4))
rep("2·L+T1+T2 − T4", ens({L: 2, T1: 1, T2: 1}) - ens(T4))
rep("контроль: добавить pair12_s36 к T4", ens(T4 + ["pair12_s36"]) - ens(T4))
rep("контроль: заменить P1 на pair12_s36", ens(["pair12_s36", P2, T1, T2]) - ens(T4))
big = T4 + NEW
print("состав из 12 сетей без канала (T4 + 8 сетей новой настройки):")
rep("big − T4", ens(big) - ens(T4))
for w in (1, 2, 3, 4, 6, 9, 12): rep(f"big + {w}·L − big", ens({**{k: 1 for k in big}, L: w}) - ens(big))
# λ-скан чистой дельты канала: E + λ·(L − (P1+P2)/2)
dl = z[L] - (z[P1] + z[P2])/2
for nm, E in (("T4", T4), ("big", big), ("pair-only P1+P2", [P1, P2])):
    base = sum(z[k] for k in E)/len(E); b0 = nd(base)
    for lam in (0.25, 0.5, 0.75, 1.0, 1.5): rep(f"{nm} + {lam}·δ(L−P̄) − {nm}", nd(base + lam*dl) - b0)
# то же, но контрольная дельта сида: P1 − P2... (шум сида в роли «дельты»): E + λ·(P1 − (P2+pair12_s36)/2)
dc = z["pair12_s37"] - (z["pair12_s36"] + z["pair12_s39"])/2
base = sum(z[k] for k in big)/len(big); b0 = nd(base)
for lam in (0.25, 0.5, 1.0): rep(f"контроль: big + {lam}·δсида(s37 − s36,s39)", nd(base + lam*dc) - b0)
