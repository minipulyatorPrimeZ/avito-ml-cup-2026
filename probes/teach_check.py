import sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts, ndcg_per_feed
f = parts(r"D:\avitoTech\competition\competition", "train")[0]
t = pq.read_table(f, columns=["feed_id", "timestamp", "target", "pos"])
off = t.column("target").combine_chunks().offsets.to_numpy()
y = t.column("target").combine_chunks().flatten().to_numpy()
pos = t.column("pos").combine_chunks().flatten().to_numpy()
fid = np.repeat(t.column("feed_id").to_numpy(), np.diff(off))
z = np.load(r"D:\avitoTech\tmp\teach_test\%s.npz" % f.name)["z"]
rq = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(rq["feed_id"].tolist(), rq["q"].tolist()))
q = np.array([qmap.get(int(x), 0) for x in fid])
ok = np.isfinite(z)
print("строк", len(z), "покрыто", ok.mean())
for nm, m in (("все (дни<=8)", ok), ("случайные q>0.9", ok & (q > 0.9))):
    for sn, s in (("учитель", z), ("случайно", np.random.rand(len(z))), ("-pos", -pos.astype(float))):
        _, v = ndcg_per_feed(fid[m], s[m], y[m])
        print(f"{nm:18s} {sn:8s} NDCG {v.mean():.4f} лент {len(v)}")
