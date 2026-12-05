import os, sys, ctypes
os.environ["OMP_NUM_THREADS"]="4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq
from common import parts, L
DATA = r"D:/avitoTech/competition/competition"
for split in ["val", "test"]:
    fs = parts(DATA, split)
    t = pq.read_table(fs[0])
    if split == "val": print(t.schema.names)
    rows = []; 
    stats = {k: [] for k in ["f1","f2","f3","f4","f5","item_id","item_id__embedding_idx","category_id"]}
    first=[];last=[];last2=[];n_all=[];dup=0;nf=0
    posrel=[]; adj=[]
    for f in fs[:32]:
        t = pq.read_table(f)
        cols = {k: L(t[k]) for k in stats}
        tg = L(t["target"]) if "target" in t.schema.names else None
        n = len(t)
        for i in range(n):
            it = cols["item_id"][i]; m = len(it); nf += 1
            if len(np.unique(it)) < m: dup += 1
            if m < 10: continue
            pos = np.arange(m)
            for k in stats:
                v = cols[k][i].astype(np.float64)
                if v.std() == 0: continue
                r = np.argsort(np.argsort(v))
                stats[k].append(np.corrcoef(pos, r)[0,1])
            # соседние категории одинаковы?
            c = cols["category_id"][i]
            adj.append(((c[1:]==c[:-1]).mean(), 1.0*sum((np.bincount(c)/m)**2)))
            if tg is not None:
                y = tg[i]
                first.append(y[0]); last.append(y[-1]); last2.append(y[-2]); n_all.append(y.mean())
                p = np.flatnonzero(y)
                if len(p)>1: posrel.append(np.abs(np.diff(p)).mean()/m)
    print(split, "feeds", nf, "with dup items", dup)
    for k in stats:
        a = np.array(stats[k]); print(f"  rho(file pos, {k}) mean {a.mean():+.4f} se {a.std()/np.sqrt(len(a)):.4f}  mean|rho| {np.abs(a).mean():.4f}")
    a = np.array(adj); print("  adjacent same-cat rate %.4f vs expected under shuffle %.4f" % (a[:,0].mean(), a[:,1].mean()))
    if first:
        print("  CTR first %.4f last %.4f last-1 %.4f mean %.4f; mean gap between positives/len %.4f (shuffle expect ~0.33)" % (np.mean(first), np.mean(last), np.mean(last2), np.mean(n_all), np.mean(posrel)))
