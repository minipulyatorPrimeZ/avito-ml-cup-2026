"""C4: траектория f5 в train (32 OOF-файла): физика отклика на клик/показ; декодер на случайных лентах train -> проверка на val."""
import os, sys, ctypes, glob
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs"
NET = "nn_pair12_s36"
CACHE = r"D:\avitoTech\tmp\fable\cache\c4_tr.parquet"
if os.path.exists(CACHE):
    tr = pd.read_parquet(CACHE)
else:
    out = []
    names = sorted(os.listdir(os.path.join(R, NET, "oof_train")))
    for i, nm in enumerate(names):
        t = pq.read_table(os.path.join(r"D:\avitoTech\competition\competition\train\impressions", nm),
                          columns=["feed_id", "timestamp", "item_id", "f4", "f5", "target", "pos"])
        n = np.diff(t["item_id"].combine_chunks().offsets.to_numpy())
        d = {"feed": np.repeat(t["feed_id"].to_numpy(), n), "ts": np.repeat(t["timestamp"].to_numpy(), n), "fi": np.full(n.sum(), i, np.int8)}
        for c in ["item_id", "f4", "f5", "target", "pos"]:
            d[c] = t[c].combine_chunks().values.to_numpy(zero_copy_only=False)
        d = pd.DataFrame(d)
        o = pq.read_table(os.path.join(R, NET, "oof_train", nm), columns=["feed_id", "item_id", "score"]).to_pandas()
        o = o.groupby(["feed_id", "item_id"], as_index=False).score.mean()
        d = d.merge(o, left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left").drop(columns="feed_id")
        out.append(d)
        print(i, nm[:10], len(d), flush=True)
    tr = pd.concat(out, ignore_index=True)
    tr.to_parquet(CACHE + ".tmp"); os.replace(CACHE + ".tmp", CACHE)
print("train строк", len(tr), "лент", tr.feed.nunique(), "без скора", tr.score.isna().mean(), flush=True)
rq = np.load(r"D:\avitoTech\feats\rnd.npz")
tr["q"] = rq["q"][np.searchsorted(rq["feed_id"], tr.feed.values)]


def fut(rows, stream, K=3):
    """Для строк rows (item_id, ts) — следующие/прошлые показы товара в stream (строго позже/раньше по ts)."""
    s = stream.sort_values(["item_id", "ts"])
    key = s.item_id.values.astype(np.int64) * (1 << 32) + s.ts.values.astype(np.int64)
    it, ts, f5 = s.item_id.values, s.ts.values, s.f5.values
    rk = rows.item_id.values.astype(np.int64) * (1 << 32) + rows.ts.values.astype(np.int64)
    hi = np.searchsorted(key, rk, side="right")
    lo = np.searchsorted(key, rk, side="left") - 1
    end = np.searchsorted(it, rows.item_id.values, side="right")
    o = {}
    N = len(key)
    for k in range(K):
        j = hi + k
        ok = j < end
        jj = np.minimum(j, N - 1)
        o[f"d5n{k + 1}"] = np.where(ok, f5[jj] - rows.f5.values, np.nan)
        o[f"dtn{k + 1}"] = np.where(ok, (ts[jj] - rows.ts.values) / 3600.0, np.nan)
        j = lo - k
        jj = np.maximum(j, 0)
        ok = (j >= 0) & (it[jj] == rows.item_id.values)
        o[f"d5p{k + 1}"] = np.where(ok, f5[jj] - rows.f5.values, np.nan)
        o[f"dtp{k + 1}"] = np.where(ok, (rows.ts.values - ts[jj]) / 3600.0, np.nan)
    o["nfut"] = (end - hi).astype(np.float32)
    ok = end > hi
    jj = np.maximum(end - 1, 0)
    o["d5l"] = np.where(ok, f5[jj] - rows.f5.values, np.nan)
    o["dtl"] = np.where(ok, (ts[jj] - rows.ts.values) / 3600.0, np.nan)
    return pd.DataFrame(o, index=rows.index)


# --- 1. физика: плотный поток (все 32 файла)
F = fut(tr, tr, K=1)
x = pd.concat([tr[["target", "pos", "q", "f5"]], F[["d5n1", "dtn1", "d5p1", "dtp1"]]], axis=1)
print("--- физика (поток 32 файла): P(вверх)/P(ноль)/P(вниз) следующего показа")
for lo, hi in ((0, 0.25), (0.25, 1), (1, 4), (4, 24)):
    for lab, k in (("клик", x.target == 1), ("нет, pos<5", (x.target == 0) & (x.pos < 5)), ("нет, pos>=40", (x.target == 0) & (x.pos >= 40))):
        kk = k & (x.dtn1 >= lo) & (x.dtn1 < hi)
        d = x.d5n1[kk]
        kb = k & (x.dtp1 >= lo) & (x.dtp1 < hi)
        b = -x.d5p1[kb]
        print(f"dt {lo}-{hi}ч {lab:13s} n={kk.sum():7d} вперёд: вверх {np.mean(d > 0):.3f} ноль {np.mean(d == 0):.3f} вниз {np.mean(d < 0):.3f} ср {d.mean():+.5f} | "
              f"назад: вверх {np.mean(b > 0):.3f} ноль {np.mean(b == 0):.3f} вниз {np.mean(b < 0):.3f} ср {b.mean():+.5f}")
del F, x
# --- 2. декодер: поток плотности test (14 файлов), обучающие строки — случайные ленты train (q>0.9) из всех 32 файлов
stream = tr[tr.fi < 14]
rnd = tr[(tr.q > 0.9)].copy()
print("случайных лент train", rnd.feed.nunique(), "CTR", rnd.target.mean(), flush=True)
rnd = pd.concat([rnd, fut(rnd, stream)], axis=1)
g = rnd.groupby("feed").score
rnd["z"] = (rnd.score - g.transform("mean")) / (g.transform("std") + 1e-9)
rnd["z"] = rnd.z.fillna(0)
print("покрытие будущим показом (train случайные, поток 14 файлов):", (rnd.nfut > 0).mean())
vt = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
v = vt[vt.split == 0].copy()
v = pd.concat([v, fut(v, vt)], axis=1)
p = pd.read_parquet(os.path.join(R, NET, "val_pred.parquet"))[["feed_id", "item_id", "score"]].groupby(["feed_id", "item_id"], as_index=False).score.mean()
v = v.merge(p, left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left")
g = v.groupby("feed").score
v["z"] = ((v.score - g.transform("mean")) / (g.transform("std") + 1e-9)).fillna(0)
v["day"] = (v.ts + 3 * 3600) // 86400 - 20702
fday = v.groupby("feed").day.first()
BASE = ["z", "f5", "f4"]
PAST = [f"d5p{k}" for k in (1, 2, 3)] + [f"dtp{k}" for k in (1, 2, 3)]
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]


def nd(s):
    f, y = ndcg_per_feed(v.feed.values, np.asarray(s), v.target.values)
    return pd.Series(y, index=f)


def fit(cols, data, seeds=(0, 1)):
    ms = []
    for sd in seeds:
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=10, verbose=-1, n_jobs=4, random_state=sd)
        m.fit(data[cols], data.target)
        ms.append(m)
    return ms


def pred(ms, cols, data):
    return np.mean([m.predict_proba(data[cols])[:, 1] for m in ms], axis=0)


n0 = nd(v.z.values)
print(f"val {NET}: {n0.mean():.5f}")
res = {}
for nm, cols in (("base", BASE), ("past", BASE + PAST), ("fut", BASE + FUT)):
    ms = fit(cols, rnd)
    res[nm] = nd(pred(ms, cols, v))
    print(f"декодер train-случайные -> val, {nm}: {res[nm].mean():.5f}", flush=True)
    if nm == "fut":
        imp = pd.Series(ms[0].booster_.feature_importance("gain"), index=cols)
        print((imp / imp.sum()).round(3).to_dict())
for a, b in (("past", "base"), ("fut", "base")):
    d = res[a] - res[b]
    dd = fday.reindex(d.index)
    print(f"{a} − {b}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | д16 {d[dd == 16].mean():+.5f} д18 {d[dd == 18].mean():+.5f}")
d = res["fut"] - n0
print(f"fut − сеть: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}")
