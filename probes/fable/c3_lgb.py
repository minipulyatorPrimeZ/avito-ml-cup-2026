"""C3: сколько NDCG даёт траектория f5 (следующие показы товара в val+test) поверх ансамбля. CV по лентам val, плацебо — прошлые показы."""
import os, sys, ctypes
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs"
NETS = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37"]
df = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
df["day"] = (df.ts + 3 * 3600) // 86400 - 20702
df = df.sort_values(["item_id", "ts", "feed"]).reset_index(drop=True)
g = df.groupby("item_id", sort=False)
df["cnt"] = g.ts.transform("size")
df["rk"] = g.cumcount()
for k in (1, 2, 3):
    for c in ["ts", "f5", "f4"]:
        df[f"n{k}_{c}"] = g[c].shift(-k)
        df[f"p{k}_{c}"] = g[c].shift(k)
df["l_f5"] = g.f5.transform("last"); df["l_ts"] = g.ts.transform("last")
df["mx_f5"] = g.f5.transform("max"); df["mn_f5"] = g.f5.transform("min")
v = df[df.split == 0].copy()
for k in (1, 2, 3):
    for s in "np":
        v[f"d5{s}{k}"] = (v[f"{s}{k}_f5"] - v.f5)
        v[f"dt{s}{k}"] = (v[f"{s}{k}_ts"] - v.ts).abs() / 3600.0
        v[f"d4{s}{k}"] = (v[f"{s}{k}_f4"] - v.f4)
v["d5l"] = v.l_f5 - v.f5; v["dtl"] = (v.l_ts - v.ts) / 3600.0
v["nfut"] = v.cnt - v.rk - 1
v["fmax"] = v.mx_f5 - v.f5; v["fmin"] = v.mn_f5 - v.f5
# ансамбль
z = None
for n in NETS:
    p = pd.read_parquet(os.path.join(R, n, "val_pred.parquet"))[["feed_id", "item_id", "score"]]
    gg = p.groupby("feed_id").score
    p["z"] = (p.score - gg.transform("mean")) / (gg.transform("std") + 1e-9)
    p = p.groupby(["feed_id", "item_id"], as_index=False).z.mean()
    z = p if z is None else z.merge(p, on=["feed_id", "item_id"], suffixes=("", "_" + n))
zc = [c for c in z.columns if c.startswith("z")]
z["zs"] = z[zc].sum(axis=1)
v = v.merge(z[["feed_id", "item_id", "zs"]], left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left")
print("строк", len(v), "без скора", v.zs.isna().sum(), flush=True)
v["zs"] = v.zs.fillna(0)
gz = v.groupby("feed").zs
v["zr"] = gz.rank(ascending=False)
v["flen"] = gz.transform("size")
BASE = ["zs", "zr", "flen", "f5", "f4", "f1", "f2", "f3", "category_id"]
PAST = [f"d5p{k}" for k in (1, 2, 3)] + [f"dtp{k}" for k in (1, 2, 3)] + ["rk"]
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]
feeds = v.feed.unique()
rng = np.random.RandomState(0)
fold = dict(zip(feeds, rng.randint(0, 5, len(feeds))))
v["fold"] = v.feed.map(fold)
fday = v.groupby("feed").day.first()


def run(cols, seed=0):
    out = np.zeros(len(v))
    for f in range(5):
        tr, te = v[v.fold != f], v[v.fold == f]
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=10, verbose=-1, n_jobs=4, random_state=seed)
        m.fit(tr[cols], tr.target)
        out[v.fold.values == f] = m.predict_proba(te[cols])[:, 1]
    return out


def nd(s):
    f, x = ndcg_per_feed(v.feed.values, np.asarray(s), v.target.values)
    return pd.Series(x, index=f)


n0 = nd(v.zs.values)
print(f"ансамбль 4 сетей: {n0.mean():.5f}", flush=True)
res = {}
for nm, cols in (("base", BASE), ("base+past", BASE + PAST), ("base+fut", BASE + FUT), ("base+past+fut", BASE + PAST + FUT)):
    s = np.mean([run(cols, sd) for sd in (0, 1)], axis=0)
    res[nm] = nd(s)
    v["s_" + nm] = s
    print(f"{nm:14s} {res[nm].mean():.5f}", flush=True)


def cmp(a, b, lab):
    d = (res[a] - res[b])
    dd = fday.reindex(d.index)
    print(f"{lab}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | д16 {d[dd == 16].mean():+.5f} д18 {d[dd == 18].mean():+.5f}")


cmp("base+past", "base", "плацебо (прошлые) − base")
cmp("base+fut", "base", "будущие − base")
cmp("base+past+fut", "base+past", "будущие поверх прошлых")
# по доле кандидатов ленты с будущим показом
cov = v.assign(h=v.nfut > 0).groupby("feed").h.mean()
d = res["base+past+fut"] - res["base+past"]
q = cov.reindex(d.index)
for lo, hi in ((-1, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01)):
    k = (q > lo) & (q <= hi)
    print(f"доля с будущим показом {lo}-{hi}: лент {k.sum()} Δ {d[k].mean():+.5f} ± {d[k].std() / np.sqrt(max(k.sum(), 1)):.5f}")
print("покрытие будущим показом: val", (v.nfut > 0).mean(), "по дням", v.assign(h=v.nfut > 0).groupby("day").h.mean().to_dict())
t = df[df.split == 1]
print("test по дням (доля кандидатов с более поздним показом в test):", t.assign(h=(t.cnt - t.rk - 1) > 0).groupby("day").h.mean().round(3).to_dict())
v[["feed", "item_id", "target", "zs"] + ["s_" + k for k in res]].to_parquet(r"D:\avitoTech\tmp\fable\cache\c3_pred.parquet")
