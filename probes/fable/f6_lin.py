"""F6: однопараметрические поправки z + λ·g поверх сети с f5 (λ подбирается на другой половине лент). Меньше шума, чем LGB-остаток."""
import os, sys, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
C = r"D:\avitoTech\tmp\fable\cache"; R = r"D:\avitoTech\competition\runs"
tag = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else ""
F = dict(np.load(os.path.join(C, f"f2_{tag}.npz")))
p4 = os.path.join(C, f"f4_{tag}.npz")
if os.path.exists(p4): F.update(dict(np.load(p4)))
v = pd.DataFrame(F)
if tag.startswith("v2"):
    runs = [("far_lead", "val2_pred.parquet"), ("far_lead_s22", "val2_pred.parquet")]
    m = np.load(r"D:\avitoTech\val2\meta.npz"); good = set(m["feed_id"][m["q"] > 0.9].tolist())
    v = v[v.feed.isin(good)].reset_index(drop=True)
elif base == "lead": runs = [("far_lead_vfull", "val_pred.parquet"), ("far_lead_s22_vfull", "val_pred.parquet")]
elif base == "day": runs = [("far_leadr", "val_pred.parquet"), ("far_leadr_s22", "val_pred.parquet")]
else: runs = [("far_leadr_vfull", "val_pred.parquet"), ("far_leadr_s22_vfull", "val_pred.parquet")]
v["rk"] = v.groupby(["feed", "item"]).cumcount(); zs = 0
for r, f in runs:
    p = pq.read_table(os.path.join(R, r, f)).to_pandas(); p["rk"] = p.groupby(["feed_id", "item_id"]).cumcount()
    g = p.groupby("feed_id").score; p["z"] = (p.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    mm = v[["feed", "item", "rk"]].merge(p[["feed_id", "item_id", "rk", "z"]], left_on=["feed", "item", "rk"], right_on=["feed_id", "item_id", "rk"], how="left")
    zs = zs + mm.z.values
z = zs / len(runs)
fv, yv = v.feed.values, v.target.values
day = ((v.ts + 3 * 3600) // 86400 - 20702).values
def nd(sc):
    f, y = ndcg_per_feed(fv, np.asarray(sc), yv); return pd.Series(y, index=f)
n0 = nd(z); fday = pd.Series(day, index=fv).groupby(level=0).first().reindex(n0.index)
half = (pd.util.hash_array(n0.index.values) % 2).astype(bool)
print(f"{tag} {runs[0][0]}: база {n0.mean():.5f}, лент {len(n0)}", flush=True)
d5p = np.nan_to_num(v.d5_prev.values, nan=0.0)
G = {"Δf5 назад (clip ±0.1)": np.clip(d5p, -0.1, 0.1) * 10, "1[Δf5 назад > 0]": (d5p > 0) * 1.0,
     "log1p прошлых показов": np.log1p(v.n_past.values), "log1p будущих показов (в сети)": np.log1p(v.n_fut.values),
     "исчез: был раньше, нет позже": ((v.n_past.values > 0) & (v.n_fut.values == 0)) * 1.0,
     "буд. истории: log1p всех": np.log1p(v.hf_all.values), "буд. истории: log1p кликов ленты": np.log1p(v.hf_c11.values),
     "буд. истории: свежие (поз<8)": np.log1p(v.hf_p8.values), "буд. истории: Σ1/(1+поз)": v.hf_ipos.values,
     "буд. истории: контакты e4": np.log1p(v.hf_e4.values), "буд. истории: e2+e3": np.log1p(v.hf_e2.values + v.hf_e3.values),
     "прош. истории: log1p всех": np.log1p(v.hp_all.values), "истории обе: log1p": np.log1p(v.hf_all.values + v.hp_all.values),
     "истории/показы: (hf_c11+1)/(n_fut+n_past+3)": np.log((v.hf_c11.values + v.hp_c11.values + 1) / (v.n_fut.values + v.n_past.values + 3))}
if "cvf_sum" in v:
    G.update({"covis буд.: log1p Σпересеч": np.log1p(v.cvf_sum.values), "covis буд.: 1[есть]": (v.cvf_n1.values > 0) * 1.0, "covis буд.: норм": v.cvf_nrm.values * 10,
              "covis прош.: log1p Σ": np.log1p(v.cvp_sum.values), "covis оба: log1p Σ": np.log1p(v.cvf_sum.values + v.cvp_sum.values),
              "covis оба: max пересеч": np.log1p(np.maximum(v.cvf_max.values, v.cvp_max.values))})
LAM = [-0.6, -0.3, -0.15, -0.07, 0.07, 0.15, 0.3, 0.6, 1.2]
for nm, g in G.items():
    D = {l: nd(z + l * g) - n0 for l in LAM}
    out = pd.Series(0.0, index=n0.index); ch = []
    for a, b in ((half, ~half), (~half, half)):
        best = max(LAM, key=lambda l: D[l][a].mean())
        if D[best][a].mean() <= 0: best = None
        ch.append(best)
        if best is not None: out[b] = D[best][b]
    s = f"{nm:44s} λ {str(ch):16s} Δ {out.mean():+.5f} ± {out.std() / np.sqrt(len(out)):.5f} |"
    for x in sorted(np.unique(fday)):
        k = (fday == x).values
        if k.sum() > 50: s += f" д{x} {out[k].mean():+.5f}"
    bl = max(LAM, key=lambda l: D[l].mean())
    s += f" | лучший λ на всём {bl}: {D[bl].mean():+.5f}"
    print(s, flush=True)
