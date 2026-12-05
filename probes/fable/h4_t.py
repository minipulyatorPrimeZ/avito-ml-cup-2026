import pyarrow.parquet as pq, numpy as np, glob, os, time
D=r"D:\avitoTech\competition\competition"
fs=sorted(glob.glob(os.path.join(D,"train","impressions","*.parquet")))
print(os.path.getsize(fs[5])/1e6,"MB")
t=time.time(); tb=pq.read_table(fs[5],columns=["item_id","f2"]); print(time.time()-t, tb.num_rows)
t=time.time(); tb=pq.read_table(fs[6],columns=["item_id","f2","history__item_id"]); print(time.time()-t)
