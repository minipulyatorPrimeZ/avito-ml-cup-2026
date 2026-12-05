import os, sys, ctypes
os.environ["OMP_NUM_THREADS"]="1"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pandas as pd, pyarrow.parquet as pq
from common import ndcg_per_feed, parts
R = r"D:/avitoTech/competition/runs/"
names = ["nn_pair12_s36","nn_pair12_s37","nn_cv_e12s3","nn_cv_e12s4"]
df = None
for n in names:
    d = pd.read_parquet(R+n+"/val_pred.parquet").rename(columns={"score": n})
    df = d if df is None else df.merge(d[["feed_id","item_id",n]], on=["feed_id","item_id"])
print(len(df), df.columns.tolist())
ts = pd.concat([pq.read_table(f, columns=["feed_id","timestamp"]).to_pandas() for f in parts(r"D:/avitoTech/competition/competition","val")])
dayf = dict(zip(ts.feed_id, (ts.timestamp+3*3600)//86400-20702))
g = df.groupby("feed_id")
def z(c): return (df[c]-g[c].transform("mean"))/(g[c].transform("std")+1e-9)
def rk(c): return g[c].rank()/g[c].transform("count")
def ev(s):
    f, nd = ndcg_per_feed(df.feed_id.values, s, df.target.values); return f, nd
Z = {n: z(n).values for n in names}; Rk = {n: rk(n).values for n in names}
f, base = ev(sum(Z.values())); day = np.array([dayf[x] for x in f])
def rep(lbl, s):
    _, nd = ev(s); d = nd-base
    print(f"{lbl:34s} {nd.mean():.5f}  d={d.mean():+.5f} ± {d.std()/np.sqrt(len(d)):.5f}  d16 {d[day==16].mean():+.5f} d18 {d[day==18].mean():+.5f}")
for n in names: rep(n, Z[n])
rep("z-sum (база)", sum(Z.values()))
rep("сумма сырых скоров", sum(df[n].values for n in names))
rep("ранг-среднее", sum(Rk.values()))
# лог-среднее softmax c температурой: логиты как есть => geometric mean of probs == sum raw; арифм. среднее вероятностей
P = 0
for n in names:
    e = np.exp(df[n].values - g[n].transform("max").values); P = P + e/pd.Series(e).groupby(df.feed_id.values).transform("sum").values
rep("среднее вероятностей softmax", P)
rep("log среднего вероятн.+z-sum", np.log(P+1e-12)/np.log(P+1e-12).std()+0)
# нелинейность: z обрезанный / tanh
rep("sum tanh(z/2)", sum(np.tanh(v/2) for v in Z.values()))
rep("sum z, clip[-2,4]", sum(np.clip(v,-2,4) for v in Z.values()))
for p in [1.5, 2.0]:
    rep(f"sum sign(z)|z|^{p} (верх важнее)", sum(np.sign(v)*np.abs(v)**p for v in Z.values()))
print("std сырого скора в ленте по сетям:", {n: round(float(g[n].std().mean()),3) for n in names})
