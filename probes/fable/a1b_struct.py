import os, sys
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq
from common import parts, L
DATA = r"D:/avitoTech/competition/competition"
for split in ["val","test"]:
    R = {k: [] for k in ["f1","f2","f3","category_id"]}; adj=[]; ys=[]
    for f in parts(DATA, split)[:24]:
        t = pq.read_table(f, columns=list(R)+(["target"] if split=="val" else []))
        C = {k: L(t[k]) for k in R}
        tg = L(t["target"]) if split=="val" else None
        for i in range(len(t)):
            c = C["category_id"][i]; m = len(c)
            if m < 10: continue
            pos = np.arange(m)
            for k in R:
                v = C[k][i].astype(float)
                if v.std() > 0: R[k].append(np.corrcoef(pos, v)[0,1])
            nc = np.bincount(c); adj.append(((c[1:]==c[:-1]).mean(), (nc*(nc-1)).sum()/(m*(m-1))))
            if tg is not None:
                y = tg[i]; p = np.flatnonzero(y)
                ys.append((p/(m-1)).mean())
    for k in R:
        a = np.array(R[k]); print(split, k, "pearson(pos, value) %+.4f ± %.4f" % (a.mean(), a.std()/np.sqrt(len(a))))
    a = np.array(adj); print(split, "adjacent same-cat %.4f expected %.4f ± %.4f" % (a[:,0].mean(), a[:,1].mean(), (a[:,0]-a[:,1]).std()/np.sqrt(len(a))))
    if ys: print("mean rel. position of positives %.4f ± %.4f" % (np.mean(ys), np.std(ys)/np.sqrt(len(ys))))
