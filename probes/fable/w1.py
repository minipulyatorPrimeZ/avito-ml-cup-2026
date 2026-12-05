import os, sys
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
from pathlib import Path
D = Path(r"D:\avitoTech\competition\competition")
def ncand(split, k):
    out=[]
    for f in parts(D, split)[:k]:
        t = pq.read_table(f, columns=["item_id"])
        out.append(pc.list_value_length(t.column("item_id")).to_numpy())
    return out
tr = ncand("train", 4); va = np.concatenate(ncand("val", 64)); te = np.concatenate(ncand("test", 64))
# вес ленты в обучении: 1/(число лент в её батче), батчи как в Block.batches (max_tokens 12000, max_bs 256)
W=[]; N=[]; bs_all=[]
for nc in tr:
    order = np.argsort(nc, kind="stable"); cur=[]; curmax=0; out=[]
    for f in order:
        m = max(curmax, nc[f])
        if cur and (m*(len(cur)+1) > 12000 or len(cur) >= 256):
            out.append(cur); cur=[]; m=nc[f]
        cur.append(f); curmax=m
    out.append(cur)
    for b in out:
        W += [1.0/len(b)]*len(b); N += list(nc[b]); bs_all.append(len(b))
W=np.array(W); N=np.array(N); bs_all=np.array(bs_all)
print("батчей на файл", len(bs_all)/4, "размер батча: мин", bs_all.min(), "медиана", np.median(bs_all), "макс", bs_all.max())
edges=[0,20,30,50,80,120,200,10**6]
print("длина ленты | доля лент train | доля веса градиента train | доля лент val | доля лент test | вес на ленту (отн. среднего)")
for lo,hi in zip(edges[:-1],edges[1:]):
    k=(N>lo)&(N<=hi)
    print(f"{lo+1:4d}-{hi:<7d} {k.mean():.3f}  {W[k].sum()/W.sum():.3f}  {((va>lo)&(va<=hi)).mean():.3f}  {((te>lo)&(te<=hi)).mean():.3f}  {W[k].mean()/W.mean():.2f}")
print("средняя длина: train", N.mean(), "train взвешенно", (N*W).sum()/W.sum(), "val", va.mean(), "test", te.mean())
print("эффективный объём (sum w)^2/sum w^2 / n:", W.sum()**2/(W**2).sum()/len(W))
