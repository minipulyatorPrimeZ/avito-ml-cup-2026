"""C6: выигрыш от будущей траектории f5 при окне будущего как у лент привата.
Сценарии потока: last — только свой день (аналог последнего дня test, 29.09); mid — свой день + один следующий день данных
(д16: +д18; д18: +д20) — аналог 28.09; full — всё (считано в c5: +0.00270 ± 0.00080). Признак и декодер (CV по лентам val) строятся при том же окне."""
import os, sys, ctypes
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
vt["day"] = (vt.ts + 3 * 3600) // 86400 - 20702
# состав test: паблик = первые 30% лент по времени
tf = vt[vt.split == 1].groupby("feed").agg(ts=("ts", "first"), day=("day", "first")).sort_values("ts")
tf["pub"] = np.arange(len(tf)) < 0.3 * len(tf)
print("test: лент по дням", tf.groupby("day").size().to_dict(), "| доля паблика по дням", tf.groupby("day").pub.mean().round(3).to_dict())
tt = vt[vt.split == 1]
s = tt.sort_values(["item_id", "ts"])
s["nf"] = s.groupby("item_id").cumcount(ascending=False)
s = s.merge(tf[["pub"]], left_on="feed", right_index=True)
print("test: покрытие будущим показом: паблик", round((s.nf[s.pub] > 0).mean(), 4), "приват", round((s.nf[~s.pub] > 0).mean(), 4),
      "| приват по дням", s[~s.pub].assign(h=s.nf > 0).groupby("day").h.mean().round(3).to_dict(), flush=True)
v0 = vt[vt.split == 0].copy().reset_index(drop=True)
for n in NETS:
    p = pd.read_parquet(os.path.join(R, n, "val_pred.parquet"))[["feed_id", "item_id", "score"]].groupby(["feed_id", "item_id"], as_index=False).score.mean()
    gg = p.groupby("feed_id").score
    p["z_" + n] = (p.score - gg.transform("mean")) / (gg.transform("std") + 1e-9)
    v0 = v0.merge(p[["feed_id", "item_id", "z_" + n]], left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left").drop(columns="feed_id")
v0["zs"] = v0[["z_" + n for n in NETS]].fillna(0).sum(axis=1)
v0 = v0[v0.day.isin([16, 18])].reset_index(drop=True)
feeds = v0.feed.unique()
fold = dict(zip(feeds, np.random.RandomState(0).randint(0, 5, len(feeds))))
v0["fold"] = v0.feed.map(fold).values
fday = v0.groupby("feed").day.first()
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]
COLS = ["f5", "f4"] + FUT
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
         reg_lambda=10, verbose=-1, n_jobs=4)


def nd(v, sc):
    f, y = ndcg_per_feed(v.feed.values, np.asarray(sc), v.target.values)
    return pd.Series(y, index=f)


n_ens = nd(v0, v0.zs.values)
print(f"ансамбль 4: {n_ens.mean():.5f}", flush=True)
SC = {"last": {16: [16], 18: [18]}, "mid": {16: [16, 18], 18: [18, 20]}}
for nm, mp in SC.items():
    parts = []
    for d, days in mp.items():
        r = v0[v0.day == d]
        parts.append(fut(r, vt[vt.day.isin(days)]))
    v = pd.concat([v0, pd.concat(parts).reindex(v0.index)], axis=1)
    cov = v.assign(h=v.nfut > 0).groupby("day").h.mean().round(3).to_dict()
    out = np.zeros(len(v))
    for f in range(5):
        tr, te = v[v.fold != f], v[v.fold == f]
        lr = LogisticRegression(C=100).fit(tr[["zs"]], tr.target)
        a, b = lr.coef_[0, 0], lr.intercept_[0]
        r = 0
        for sd in (0, 1):
            m = lgb.LGBMClassifier(random_state=sd, **P).fit(tr[COLS], tr.target, init_score=a * tr.zs.values + b)
            r = r + m.predict(te[COLS], raw_score=True) / 2
        out[v.fold.values == f] = a * te.zs.values + r
    d = nd(v, out) - n_ens
    dd = fday.reindex(d.index)
    print(f"{nm}: покрытие по дням {cov} | Δ {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | "
          f"д16 {d[dd == 16].mean():+.5f} ± {d[dd == 16].std() / np.sqrt((dd == 16).sum()):.5f} | д18 {d[dd == 18].mean():+.5f} ± {d[dd == 18].std() / np.sqrt((dd == 18).sum()):.5f}", flush=True)
    # по времени суток ленты (остаток своего дня)
    hrs = v.groupby("feed").ts.first().reindex(d.index)
    h = ((hrs + 3 * 3600) % 86400) / 3600
    for lo, hi in ((0, 12), (12, 18), (18, 24)):
        k = ((h >= lo) & (h < hi)).values
        print(f"   час ленты {lo}-{hi}: лент {k.sum()} Δ {d[k].mean():+.5f} ± {d[k].std() / np.sqrt(k.sum()):.5f}", flush=True)
print("готово")
