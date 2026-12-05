"""F3: прирост каналов сверх сети с f5 (LGB-остаток, init_score = логит сети), CV по лентам.
  python f3_eval.py v2A | v2AB | val96 | valall"""
import os, sys, ctypes, time
os.environ["OMP_NUM_THREADS"] = "6"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, lightgbm as lgb, pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
C = r"D:\avitoTech\tmp\fable\cache"; R = r"D:\avitoTech\competition\runs"
tag = sys.argv[1]
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:.0f}s]", *a, flush=True)
F = dict(np.load(os.path.join(C, f"f2_{tag}.npz")))
p4 = os.path.join(C, f"f4_{tag}.npz")
if os.path.exists(p4): F.update(dict(np.load(p4)))
v = pd.DataFrame(F)
isv2 = tag.startswith("v2")
if isv2:
    runs = [("far_lead", "val2_pred.parquet"), ("far_lead_s22", "val2_pred.parquet")]
    if os.environ.get("FBASE") == "imlp": runs = [("far_imlp", "val2_pred.parquet"), ("far_imlp_s22", "val2_pred.parquet")]
    m = np.load(r"D:\avitoTech\val2\meta.npz")
    good = set(m["feed_id"][m["q"] > 0.9].tolist())
    v = v[v.feed.isin(good)].reset_index(drop=True)
else:
    runs = [("far_leadr_vfull", "val_pred.parquet"), ("far_leadr_s22_vfull", "val_pred.parquet")] if "--lead" not in sys.argv else \
           [("far_lead_vfull", "val_pred.parquet"), ("far_lead_s22_vfull", "val_pred.parquet")]
v["rk"] = v.groupby(["feed", "item"]).cumcount()
zs = 0
for r, f in runs:
    p = pq.read_table(os.path.join(R, r, f)).to_pandas()
    p["rk"] = p.groupby(["feed_id", "item_id"]).cumcount()
    g = p.groupby("feed_id").score
    p["z"] = (p.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    mm = v[["feed", "item", "rk"]].merge(p[["feed_id", "item_id", "rk", "z"]], left_on=["feed", "item", "rk"], right_on=["feed_id", "item_id", "rk"], how="left")
    assert mm.z.notna().all()
    zs = zs + mm.z.values
v["zs"] = zs
v["day"] = (v.ts + 3 * 3600) // 86400 - 20702
v["hour"] = ((v.ts + 3 * 3600) % 86400) / 3600.0
# производные
v["t_gone"] = v.h_end - v.dt_last.fillna(0)                 # часов без показов до конца куска (исчезновение)
v["rate_ratio"] = (v.n_fut / np.maximum(v.h_end, 1)) / ((v.n_past + 1) / 48.0)
v["hf_share11"] = v.hf_c11 / np.maximum(v.hf_all, 1)
g = v.groupby("feed")
for c in ("hf_all", "hf_c11", "hf_p8", "hp_all", "n_fut", "n_past"):
    v["z_" + c] = (np.log1p(v[c]) - np.log1p(v[c]).groupby(v.feed).transform("mean"))
fday = v.groupby("feed").day.first()
feeds = v.feed.unique()
NF = 4
fold = dict(zip(feeds, np.random.RandomState(0).randint(0, NF, len(feeds))))
v["fold"] = v.feed.map(fold).values
log(tag, "строк", len(v), "лент", len(feeds), "дни", fday.value_counts().sort_index().to_dict())
CTX = ["f5", "f4", "h_end", "hour"]
LEAD = ["n_fut", "n_fut6", "n_fut24", "dt_next", "d5_next", "dt_last", "d5_last", "z_n_fut"]          # канал f5 (уже в сети) — в базу остатка
IMPP = ["n_past", "n_past6", "n_past24", "dt_prev", "z_n_past"]                                       # прошлые показы
D5P = ["d5_prev"]
GONE = ["t_gone", "rate_ratio"]                                                                         # исчезновение / тренд показов
HF = [c for c in v.columns if c.startswith("hf_") or c.startswith("hf24_")] + ["z_hf_all", "z_hf_c11", "z_hf_p8"]
HP = [c for c in v.columns if c.startswith("hp_")] + ["z_hp_all"]
P = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
         reg_lambda=10, verbose=-1, n_jobs=6)
yv = v.target.values; fv = v.feed.values

def nd(sc):
    f, y = ndcg_per_feed(fv, np.asarray(sc), yv)
    return pd.Series(y, index=f)

def rep(d, lab):
    dd = fday.reindex(d.index)
    s = f"{lab}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} |"
    for x in sorted(dd.unique()):
        k = dd == x
        if k.sum() > 50: s += f" д{x} {d[k].mean():+.5f}±{d[k].std() / np.sqrt(k.sum()):.5f}"
    log(s)

rs = np.random.RandomState(1)
def cv(cols, seeds=(0,)):
    out = np.zeros(len(v))
    X = v[cols].values.astype(np.float32)
    z = v.zs.values
    for f in range(NF):
        tr = np.flatnonzero(v.fold.values != f); te = np.flatnonzero(v.fold.values == f)
        lr = LogisticRegression(C=100).fit(z[tr, None], yv[tr])
        a, b = lr.coef_[0, 0], lr.intercept_[0]
        r = 0
        for sd in seeds:
            mdl = lgb.LGBMClassifier(random_state=sd, **P).fit(X[tr], yv[tr], init_score=a * z[tr] + b)
            r = r + mdl.predict(X[te], raw_score=True) / len(seeds)
        out[te] = a * z[te] + r
    return out

n0 = nd(v.zs.values)
log(f"база (2 сида far_lead*, z-сумма): NDCG {n0.mean():.5f}")
groups = [("ctx+lead (база остатка)", CTX + LEAD)]
extra = [("+ прошлые показы", IMPP), ("+ Δf5 назад", D5P), ("+ исчезновение/тренд", GONE), ("+ будущие истории", HF), ("+ прошлые истории", HP),
         ("+ истории обе", HF + HP), ("+ всё", IMPP + GONE + HF + HP)]
CVF = [c for c in v.columns if c.startswith("cvf")]; CVP = [c for c in v.columns if c.startswith("cvp")]
if CVF: extra += [("+ covis будущий", CVF), ("+ covis прошлый", CVP), ("+ covis оба", CVF + CVP), ("+ итог", D5P + HF + HP + CVF + CVP)]
only = [a for a in sys.argv[2:] if not a.startswith("--")]
res = {}
if os.environ.get("FBASE") == "imlp":
    nc = nd(cv(CTX)); rep(nc - n0, "ctx к сети без f5")
    sc0 = cv(CTX + LEAD); nb = nd(sc0); rep(nb - nc, "+ lead (канал f5) сверх ctx")
    rep(nd(cv(CTX + HF + HP)) - nc, "+ истории обе сверх ctx (без lead)")
    rep(nd(cv(CTX + LEAD + HF + HP)) - nb, "+ истории обе сверх ctx+lead")
    sys.exit()
sc0 = cv(CTX + LEAD); nb = nd(sc0)
rep(nb - n0, "ctx+lead к сети")
res["base"] = sc0
for nm, cols in extra:
    if only and not any(o in nm for o in only): continue
    sc = cv(CTX + LEAD + cols); res[nm] = sc
    rep(nd(sc) - nb, f"{nm:24s} сверх ctx+lead")
np.savez(os.path.join(C, f"f3_{tag}{len(only)}.npz"), feed=fv, **{k.replace(" ", "_"): x.astype(np.float32) for k, x in res.items()})
log("готово")
