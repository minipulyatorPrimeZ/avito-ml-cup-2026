"""Одинаково ли нарезаны ленты по длине: случайные ленты train (val2, q > 0.9) против val. Кликов на ленту и CTR по полосам числа кандидатов."""
import glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def load(files, qmap=None):
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["feed_id", "target"])
        tg = t.column("target").combine_chunks()
        off = tg.offsets.to_numpy()
        y = (tg.flatten().to_numpy() > 0).astype(np.float64)
        cs = np.r_[0, np.cumsum(y)]
        rows.append(pd.DataFrame({"feed_id": t.column("feed_id").to_numpy(), "nc": np.diff(off), "npos": cs[off[1:]] - cs[off[:-1]]}))
    return pd.concat(rows, ignore_index=True)

m = np.load(r"D:\avitoTech\val2\meta.npz")
q = pd.Series(m["q"], index=m["feed_id"])
v2 = load(sorted(glob.glob(r"D:\avitoTech\val2\train\impressions\*.parquet")))
v2["q"] = q.reindex(v2.feed_id).values
v2 = v2[v2.q > 0.9]
v = load(sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")))
bins = [0, 10, 20, 40, 70, 100, 150, 250, 400, 10000]
for nm, d in (("train случайные (val2 q>0.9)", v2), ("val", v)):
    d = d.assign(b=pd.cut(d.nc, bins))
    g = d.groupby("b", observed=True).agg(n=("nc", "size"), nc=("nc", "mean"), npos=("npos", "mean"), zero=("npos", lambda x: (x == 0).mean()))
    g["ctr"] = g.npos / g.nc
    print(f"\n{nm}: лент {len(d)}, кандидатов ср {d.nc.mean():.1f}, медиана {d.nc.median():.0f}, кликов на ленту {d.npos.mean():.2f}, лент без клика {(d.npos == 0).mean():.3f}")
    print(g.round(4).to_string())
