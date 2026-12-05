import sys, time, glob, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
fs = parts(r"D:\avitoTech\competition\competition", "train")
print(len(fs), fs[0])
t0 = time.time()
t = pq.read_table(fs[5], columns=["user_id", "timestamp", "history__item_id", "item_id"])
print("read s", time.time() - t0, "rows", t.num_rows)
u = t.column("user_id").to_numpy(); print("user0 share", (u == 0).mean(), "uniq users", len(np.unique(u)))
h = t.column("history__item_id").combine_chunks(); ln = pc.list_value_length(h).to_numpy(zero_copy_only=False)
fl = h.flatten().to_numpy(zero_copy_only=False)
print("hist len mean", ln.mean(), "max", ln.max(), "item max", fl.max(), "min", fl.min(), "nulls", h.null_count, h.flatten().null_count, fl.dtype)
c = t.column("item_id").combine_chunks().flatten().to_numpy(); print("cand item max", c.max(), c.dtype)
