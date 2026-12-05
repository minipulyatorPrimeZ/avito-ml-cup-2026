"""C1: траектории f4/f5 товара во времени (val+test) — раскрывает ли следующий показ товара клик в текущей ленте?"""
import os, sys, ctypes
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pyarrow.parquet as pq, pandas as pd
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
DATA = r"D:\avitoTech\competition\competition"
CACHE = r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet"


def load(split):
    out = []
    cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", "f1", "f2", "f3", "f4", "f5"] + (["target"] if split == "val" else [])
    for p in parts(DATA, split):
        t = pq.read_table(p, columns=cols)
        n = np.diff(t["item_id"].combine_chunks().offsets.to_numpy())
        d = {"feed": np.repeat(t["feed_id"].to_numpy(), n), "ts": np.repeat(t["timestamp"].to_numpy(), n),
             "user": np.repeat(t["user_id"].to_numpy(), n)}
        for c in cols[3:]:
            d[c] = t[c].combine_chunks().values.to_numpy(zero_copy_only=False)
        if split != "val":
            d["target"] = np.full(len(d["feed"]), -1, np.int8)
        d["split"] = np.full(len(d["feed"]), 0 if split == "val" else 1, np.int8)
        out.append(pd.DataFrame(d))
    return pd.concat(out, ignore_index=True)


if os.path.exists(CACHE):
    df = pd.read_parquet(CACHE)
else:
    df = pd.concat([load("val"), load("test")], ignore_index=True)
    df.to_parquet(CACHE + ".tmp"); os.replace(CACHE + ".tmp", CACHE)
print(len(df), df.dtypes.to_dict(), flush=True)
df = df.sort_values(["item_id", "ts", "feed"]).reset_index(drop=True)
g = df.groupby("item_id", sort=False)
for c in ["ts", "f4", "f5", "f1", "f2", "f3", "feed"]:
    df["n_" + c] = g[c].shift(-1)
    df["p_" + c] = g[c].shift(1)
df["cnt"] = g["ts"].transform("size")
print("товаров", df.item_id.nunique(), "доля кандидатов с следующим показом", df.n_ts.notna().mean(), flush=True)
# 1. шум: тот же товар, близко по времени
m = df.n_ts.notna()
dt = (df.n_ts - df.ts)[m] / 3600.0
for c in ["f4", "f5", "f2"]:
    d = (df["n_" + c] - df[c])[m]
    for lo, hi in ((0, 0.25), (0.25, 2), (2, 12), (12, 48), (48, 400)):
        k = (dt >= lo) & (dt < hi)
        print(f"{c} dt {lo}-{hi}ч n={k.sum()} доля Δ=0 {np.mean(d[k] == 0):.3f} вверх {np.mean(d[k] > 0):.3f} вниз {np.mean(d[k] < 0):.3f} "
              f"|Δ| медиана {np.median(np.abs(d[k])):.4f} ср {d[k].mean():+.5f}")
# 2. сигнал клика
v = df[(df.split == 0)].copy()
from sklearn.metrics import roc_auc_score
for c in ["f4", "f5"]:
    for side in ["n", "p"]:
        k = v[side + "_ts"].notna()
        w = v[k]
        d = (w[side + "_" + c] - w[c]) * (1 if side == "n" else -1)
        adt = np.abs(w[side + "_ts"] - w.ts) / 3600.0
        for lo, hi in ((0, 2), (2, 12), (12, 48), (48, 400)):
            kk = (adt >= lo) & (adt < hi)
            y = w.target[kk].values
            if y.sum() < 20:
                continue
            x = d[kk].values
            print(f"{c} {side} dt {lo}-{hi}ч n={kk.sum()} кликов {y.sum()} AUC(Δ) {roc_auc_score(y, x):.4f} "
                  f"ср Δ|клик {x[y == 1].mean():+.5f} ср Δ|нет {x[y == 0].mean():+.5f} P(Δ>0|клик) {np.mean(x[y == 1] > 0):.3f} P(Δ>0|нет) {np.mean(x[y == 0] > 0):.3f}")
# уровни CTR по числу показов товара в val+test
v["cb"] = np.minimum(v.cnt, 20)
print(v.groupby("cb").target.agg(["mean", "size"]).to_string())
