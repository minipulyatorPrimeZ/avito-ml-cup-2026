"""C5: поправка-остаток (LGB с init_score = логит сети) по будущей траектории f5.
(а) CV на val поверх ансамбля 4 сетей; (б) декодер, обученный на ВСЕХ лентах train (32 OOF-файла, поток 14 файлов), применён к val."""
import os, sys, ctypes, runpy
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs"
NETS = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37"]
src = open(r"D:\avitoTech\tmp\fable\c4_train.py", encoding="utf-8").read()
ns = {}
exec(src[src.index("def fut("):src.index("# --- 1.")], {"np": np, "pd": pd}, ns)
fut = ns["fut"]
vt = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
v = vt[vt.split == 0].copy().reset_index(drop=True)
v = pd.concat([v, fut(v, vt)], axis=1)
# lead по остальным f: следующий показ товара
s = vt.sort_values(["item_id", "ts"])
g = s.groupby("item_id", sort=False)
for c in ["f1", "f2", "f3", "f4"]:
    s["n_" + c] = g[c].shift(-1)
s["n_ts"] = g.ts.shift(-1)
s = s[s.split == 0]
s = s[s.n_ts > s.ts][["feed", "item_id", "n_f1", "n_f2", "n_f3", "n_f4"]].drop_duplicates(["feed", "item_id"])
v = v.merge(s, on=["feed", "item_id"], how="left")
v["dn13"] = (v.n_f1 - v.n_f3) - (v.f1 - v.f3); v["dn1"] = v.n_f1 - v.f1; v["dn2"] = v.n_f2 - v.f2; v["dn4"] = v.n_f4 - v.f4
for n in NETS:
    p = pd.read_parquet(os.path.join(R, n, "val_pred.parquet"))[["feed_id", "item_id", "score"]].groupby(["feed_id", "item_id"], as_index=False).score.mean()
    gg = p.groupby("feed_id").score
    p["z_" + n] = (p.score - gg.transform("mean")) / (gg.transform("std") + 1e-9)
    v = v.merge(p[["feed_id", "item_id", "z_" + n]], left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left").drop(columns="feed_id")
v["zs"] = v[["z_" + n for n in NETS]].fillna(0).sum(axis=1)
v["z1"] = v["z_nn_pair12_s36"].fillna(0)
v["day"] = (v.ts + 3 * 3600) // 86400 - 20702
fday = v.groupby("feed").day.first()
feeds = v.feed.unique()
fold = dict(zip(feeds, np.random.RandomState(0).randint(0, 5, len(feeds))))
v["fold"] = v.feed.map(fold).values
PAST = [f"d5p{k}" for k in (1, 2, 3)] + [f"dtp{k}" for k in (1, 2, 3)]
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]
CTX = ["f5", "f4"]
OTH = ["dn13", "dn1", "dn2", "dn4"]
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
         reg_lambda=10, verbose=-1, n_jobs=4)


def nd(sc):
    f, y = ndcg_per_feed(v.feed.values, np.asarray(sc), v.target.values)
    return pd.Series(y, index=f)


def rep(d, lab):
    dd = fday.reindex(d.index)
    print(f"{lab}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | д16 {d[dd == 16].mean():+.5f} д18 {d[dd == 18].mean():+.5f}", flush=True)


def cv(cols, zc, seeds=(0, 1)):
    out = np.zeros(len(v))
    for f in range(5):
        tr, te = v[v.fold != f], v[v.fold == f]
        lr = LogisticRegression(C=100).fit(tr[[zc]], tr.target)
        a, b = lr.coef_[0, 0], lr.intercept_[0]
        r = 0
        for sd in seeds:
            m = lgb.LGBMClassifier(random_state=sd, **P).fit(tr[cols], tr.target, init_score=a * tr[zc].values + b)
            r = r + m.predict(te[cols], raw_score=True) / len(seeds)
        out[v.fold.values == f] = a * te[zc].values + r
    return out


n_ens, n_one = nd(v.zs.values), nd(v.z1.values)
print(f"ансамбль 4: {n_ens.mean():.5f}; s36: {n_one.mean():.5f}", flush=True)
keep = {}
for nm, cols in (("past", CTX + PAST), ("fut", CTX + FUT), ("fut+oth", CTX + FUT + OTH), ("oth", CTX + OTH)):
    sc = cv(cols, "zs")
    keep[nm] = sc
    rep(nd(sc) - n_ens, f"val-CV поверх ансамбля, {nm:8s} NDCG {nd(sc).mean():.5f}, Δ")
# по дням и по наличию будущего показа у позитива
d = nd(keep["fut"]) - n_ens
pos = v[v.target == 1].assign(h=lambda x: x.nfut > 0).groupby("feed").h.max()
k = pos.reindex(d.index).values
print(f"ленты, где у позитива есть будущий показ ({k.mean():.3f}): Δ {d[k].mean():+.5f} ± {d[k].std() / np.sqrt(k.sum()):.5f}; остальные: Δ {d[~k].mean():+.5f} ± {d[~k].std() / np.sqrt((~k).sum()):.5f}")
# (б) декодер на всех лентах train
tr = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c4_tr.parquet")
stream = tr[tr.fi < 14]
tr = pd.concat([tr, fut(tr, stream)], axis=1)
gz = tr.groupby("feed").score
tr["z1"] = ((tr.score - gz.transform("mean")) / (gz.transform("std") + 1e-9)).fillna(0)
rs = np.random.RandomState(1)
k = (tr.nfut > 0) | (rs.rand(len(tr)) < 0.2)
w = np.where(tr.nfut[k] > 0, 1.0, 5.0)
tr = tr[k]
print("train строк для декодера", len(tr), "с будущим показом", (tr.nfut > 0).mean(), flush=True)
lp = np.log1p(tr.pos.values.astype(np.float64))
X0 = np.c_[tr.z1.values, lp, lp ** 2, lp ** 3]
lr = LogisticRegression(C=100, max_iter=300).fit(X0, tr.target, sample_weight=w)
off = X0 @ lr.coef_[0] + lr.intercept_[0]
print("логит train: коэф z", lr.coef_[0][0], flush=True)
lrv = LogisticRegression(C=100).fit(v[["z1"]], v.target); a1 = lrv.coef_[0, 0]
lre = LogisticRegression(C=100).fit(v[["zs"]], v.target); ae = lre.coef_[0, 0]
for nm, cols in (("past", CTX + PAST), ("fut", CTX + FUT)):
    r = 0
    for sd in (0, 1):
        m = lgb.LGBMClassifier(random_state=sd, **P).fit(tr[cols], tr.target, sample_weight=w, init_score=off)
        r = r + m.predict(v[cols], raw_score=True) / 2
    for lam in (0.5, 1.0, 1.5):
        rep(nd(a1 * v.z1.values + lam * r) - n_one, f"декодер train(все ленты)->val, {nm}, λ={lam}: поверх s36")
        rep(nd(ae * v.zs.values + lam * r) - n_ens, f"декодер train(все ленты)->val, {nm}, λ={lam}: поверх ансамбля")
    if nm == "fut":
        rep(nd(ae * v.zs.values + 0.5 * r + 0.5 * (keep["fut"] - ae * v.zs.values)) - n_ens, "среднее train-декодера и val-CV поверх ансамбля")
