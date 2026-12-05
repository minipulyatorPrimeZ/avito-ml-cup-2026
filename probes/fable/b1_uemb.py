import os, sys, ctypes
os.environ["OMP_NUM_THREADS"]="2"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq, pandas as pd
from common import parts, L
DATA = r"D:/avitoTech/competition/competition"
def load(split, nf):
    U=[];T=[];E=[]
    for f in parts(DATA, split)[:nf]:
        t = pq.read_table(f, columns=["user_id","timestamp","user_embedding"]); n=len(t)
        U.append(t["user_id"].to_numpy()); T.append(t["timestamp"].to_numpy()); E.append(L(t["user_embedding"]).flat().reshape(n,128))
    return np.concatenate(U), np.concatenate(T), np.concatenate(E).astype(np.float32)
u,t,e = load("train", 40)
ok = u != 0; u,t,e = u[ok],t[ok],e[ok]
o = np.lexsort((t,u)); u,t,e = u[o],t[o],e[o]
same = u[1:]==u[:-1]; i = np.flatnonzero(same)
dt = (t[i+1]-t[i])/3600.0
a,b = e[i],e[i+1]; cos = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1)+1e-9); ident = (a==b).all(1)
print("пары соседних лент одного пользователя (train, 40 файлов):", len(i))
for lo,hi in [(0,0.1),(0.1,1),(1,6),(6,24),(24,72),(72,1e9)]:
    m=(dt>=lo)&(dt<hi)
    if m.sum(): print(f"  dt {lo}-{hi} ч: n {m.sum():6d}  идентичны {ident[m].mean():.3f}  cos медиана {np.median(cos[m]):.4f}  10% {np.quantile(cos[m],0.1):.4f}")
day = (t+3*3600)//86400
m = same & (day[1:]==day[:-1]); j=np.flatnonzero(m); print("в тот же день: идентичны %.3f (n %d)" % ((e[j]==e[j+1]).all(1).mean(), len(j)))
m = same & (day[1:]!=day[:-1]); j=np.flatnonzero(m); print("в разные дни: идентичны %.3f (n %d)" % ((e[j]==e[j+1]).all(1).mean(), len(j)))
print("нулевых эмбеддингов:", (np.abs(e).sum(1)==0).mean())
