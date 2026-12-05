"""C2: устройство f5: когда обновляется, как прыжок после ленты связан с кликом."""
import os, sys, ctypes
os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd
df = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
df = df.sort_values(["item_id", "ts", "feed"]).reset_index(drop=True)
g = df.groupby("item_id", sort=False)
for c in ["ts", "f5", "f4"]:
    df["n_" + c] = g[c].shift(-1)
    df["p_" + c] = g[c].shift(1)
m = df.n_ts.notna()
w = df[m]
dt = (w.n_ts - w.ts) / 3600.0
ch = (w.n_f5 != w.f5)
# час суток обновления: пары с dt<0.5ч
k = dt < 0.5
hr = ((w.ts[k] + 3 * 3600) % 86400) // 3600
print("P(f5 изменился | dt<0.5ч) по часу МСК:")
print(pd.DataFrame({"h": hr, "ch": ch[k]}).groupby("h").ch.agg(["mean", "size"]).T.round(3).to_string())
# доля изменений по dt (мелко)
bins = [0, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48]
b = pd.cut(dt, bins)
print(pd.DataFrame({"b": b, "ch": ch}).groupby("b", observed=True).ch.agg(["mean", "size"]).T.round(3).to_string())
# сигнал клика: val-кандидаты, вперёд и назад, по знаку и величине
v = df[df.split == 0]
base = v.target.mean()
for side, sg in (("n", 1), ("p", -1)):
    k = v[side + "_ts"].notna()
    x = v[k]
    d = (x[side + "_f5"] - x.f5) * sg
    adt = np.abs(x[side + "_ts"] - x.ts) / 3600.0
    for lo, hi in ((0, 6), (6, 24), (24, 72), (72, 400)):
        kk = (adt >= lo) & (adt < hi)
        dd, y, lv = d[kk], x.target[kk], x.f5[kk]
        qb = pd.cut(dd, [-1, -0.05, -0.01, -1e-9, 1e-9, 0.01, 0.03, 0.06, 0.12, 0.25, 1])
        t = pd.DataFrame({"q": qb, "y": y}).groupby("q", observed=True).y.agg(["mean", "size"])
        print(f"--- {side} dt {lo}-{hi}ч  базовый CTR {y.mean():.4f}")
        print((t.assign(lift=t["mean"] / y.mean())).T.round(3).to_string())
# уровень f5 и прыжок: низкий f5 (мало статистики) — сильнее?
k = v.n_ts.notna() & ((v.n_ts - v.ts) < 24 * 3600)
x = v[k]
d = x.n_f5 - x.f5
for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1)):
    kk = (x.f5 >= lo) & (x.f5 < hi)
    y = x.target[kk]
    print(f"f5 {lo}-{hi}: n={kk.sum()} CTR {y.mean():.4f} | Δ>0.03: n={(d[kk] > 0.03).sum()} CTR {y[d[kk] > 0.03].mean():.4f} | Δ<=0: CTR {y[d[kk] <= 0].mean():.4f}")
# распределение значений f5: дискретность
print("уникальных f5:", df.f5.nunique(), "f4:", df.f4.nunique(), "доля f5==0:", (df.f5 == 0).mean(), "мин ненулевой", df.f5[df.f5 > 0].min())
print(df.f5.round(2).value_counts().sort_index().head(12).to_string())
