"""C7: декодер траектории f5, обученный на train (все ленты 32 OOF-файлов; поток 14 файлов = плотность test), без меток val -> val.
Окно будущего: sameday — только показы в тот же календарный день (как у последнего дня test); full — без ограничения."""
import os, sys, ctypes
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs"
NETS = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37"]


def fut2(rows, stream, tmax, K=3):
    s = stream.sort_values(["item_id", "ts"])
    key = s.item_id.values.astype(np.int64) * (1 << 32) + s.ts.values.astype(np.int64)
    ts, f5 = s.ts.values, s.f5.values
    it = rows.item_id.values.astype(np.int64) * (1 << 32)
    hi = np.searchsorted(key, it + rows.ts.values.astype(np.int64), side="right")
    end = np.searchsorted(key, it + np.asarray(tmax, dtype=np.int64), side="right")
    o = {}
    N = len(key)
    for k in range(K):
        j = hi + k
        ok = j < end
        jj = np.minimum(j, N - 1)
        o[f"d5n{k + 1}"] = np.where(ok, f5[jj] - rows.f5.values, np.nan)
        o[f"dtn{k + 1}"] = np.where(ok, (ts[jj] - rows.ts.values) / 3600.0, np.nan)
    o["nfut"] = np.maximum(end - hi, 0).astype(np.float32)
    ok = end > hi
    jj = np.maximum(end - 1, 0)
    o["d5l"] = np.where(ok, f5[jj] - rows.f5.values, np.nan)
    o["dtl"] = np.where(ok, (ts[jj] - rows.ts.values) / 3600.0, np.nan)
    return pd.DataFrame(o, index=rows.index)


def eod(ts):
    return ((ts.astype(np.int64) + 3 * 3600) // 86400 + 1) * 86400 - 3 * 3600 - 1


vt = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
v0 = vt[vt.split == 0].copy().reset_index(drop=True)
for n in NETS:
    p = pd.read_parquet(os.path.join(R, n, "val_pred.parquet"))[["feed_id", "item_id", "score"]].groupby(["feed_id", "item_id"], as_index=False).score.mean()
    gg = p.groupby("feed_id").score
    p["z_" + n] = (p.score - gg.transform("mean")) / (gg.transform("std") + 1e-9)
    v0 = v0.merge(p[["feed_id", "item_id", "z_" + n]], left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left").drop(columns="feed_id")
v0["zs"] = v0[["z_" + n for n in NETS]].fillna(0).sum(axis=1)
v0["day"] = (v0.ts + 3 * 3600) // 86400 - 20702
fday = v0.groupby("feed").day.first()
ae = LogisticRegression(C=100).fit(v0[["zs"]], v0.target).coef_[0, 0]


def nd(sc):
    f, y = ndcg_per_feed(v0.feed.values, np.asarray(sc), v0.target.values)
    return pd.Series(y, index=f)


n_ens = nd(v0.zs.values)
print(f"ансамбль 4: {n_ens.mean():.5f}, коэф. логита {ae:.3f}", flush=True)
tr0 = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c4_tr.parquet")
gz = tr0.groupby("feed").score
tr0["z1"] = ((tr0.score - gz.transform("mean")) / (gz.transform("std") + 1e-9)).fillna(0)
stream = tr0[tr0.fi < 14]
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]
COLS = ["f5", "f4"] + FUT
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
         reg_lambda=10, verbose=-1, n_jobs=4)
BIG = np.int64(2 ** 31 - 1)
for nm in ("sameday", "full"):
    F = fut2(tr0, stream, eod(tr0.ts.values) if nm == "sameday" else np.full(len(tr0), BIG))
    rs = np.random.RandomState(1)
    k = ((F.nfut > 0) | (rs.rand(len(tr0)) < 0.2)).values
    tr = pd.concat([tr0[k], F[k]], axis=1)
    w = np.where(tr.nfut > 0, 1.0, 5.0)
    lp = np.log1p(tr.pos.values.astype(np.float64))
    X0 = np.c_[tr.z1.values, lp, lp ** 2, lp ** 3]
    lr = LogisticRegression(C=100, max_iter=300).fit(X0, tr.target, sample_weight=w)
    off = X0 @ lr.coef_[0] + lr.intercept_[0]
    Fv = fut2(v0, vt, eod(v0.ts.values) if nm == "sameday" else np.full(len(v0), BIG))
    v = pd.concat([v0, Fv], axis=1)
    print(f"{nm}: train строк {len(tr)}, покрытие train {(F.nfut > 0).mean():.3f}, val {(Fv.nfut > 0).mean():.3f}", flush=True)
    r = 0
    for sd in (0, 1):
        m = lgb.LGBMClassifier(random_state=sd, **P).fit(tr[COLS], tr.target, sample_weight=w, init_score=off)
        r = r + m.predict(v[COLS], raw_score=True) / 2
    for lam in (0.5, 1.0, 2.0):
        d = nd(ae * v0.zs.values + lam * r) - n_ens
        dd = fday.reindex(d.index)
        print(f"  {nm} декодер train -> val поверх ансамбля, λ={lam}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | д16 {d[dd == 16].mean():+.5f} д18 {d[dd == 18].mean():+.5f}", flush=True)
    del F, tr, v
print("готово")
