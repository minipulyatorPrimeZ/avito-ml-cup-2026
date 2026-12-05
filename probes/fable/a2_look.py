import os, sys
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq
from common import parts, L
DATA = r"D:/avitoTech/competition/competition"
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = pq.read_table(parts(DATA, "val")[0])
C = {k: L(t[k]) for k in ["category_id","f1","f2","f3","f4","f5","target","item_id"]}
for i in [0, 5, 11]:
    m = len(C["f1"][i])
    print("feed", i, "n", m, "ts", t["timestamp"][i].as_py())
    for k in ["category_id","f2","f3","f1","target"]:
        v = C[k][i][:60]
        print(" ", k, np.round(v*100).astype(int) if k[0]=="f" else v)
t = pq.read_table(parts(DATA, "train")[0])
print(t.schema.names)
C = {k: L(t[k]) for k in ["category_id","f1","f2","f3","pos","target"]}
for i in [0, 5]:
    print("train feed", i, "n", len(C["f1"][i]))
    for k in ["pos","category_id","f2","f3","target"]:
        v = C[k][i][:60]
        print(" ", k, np.round(v*100).astype(int) if k[0]=="f" else v)
