"""Модели друга против наших на val: уровни, корреляция z-скоров, прирост бленда (парно по лентам, по дням)."""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = r"D:\avitoTech\competition\runs"
F = r"D:\avitoTech\friend"


def z(path):
    t = pq.read_table(path, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    g = t.groupby("feed_id").score
    t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    return t


base = z(rf"{R}\nn_cv_e12s4\val_pred.parquet")
key = base[["feed_id", "item_id"]]


def get(path):
    t = z(path)
    assert len(t) == len(base) and (t.feed_id.values == key.feed_id.values).all() and (t.item_id.values == key.item_id.values).all(), path
    return t.z.values


ours = {n: get(rf"{R}\{n}\val_pred.parquet") for n in ("nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37")}
fr = {n: get(rf"{F}\val_{n}.parquet") for n in ("n5_all_e12", "n5_cv_e12", "n5_stale_e12", "blend_n5_stale_all")}
y = base.target.values
fid = base.feed_id.values
t = pq.read_table(parts(r"D:\avitoTech\competition\competition", "val")[0], columns=["feed_id"])
import pyarrow as pa  # noqa: E402
tt = pa.concat_tables([pq.read_table(p, columns=["feed_id", "timestamp"]) for p in parts(r"D:\avitoTech\competition\competition", "val")])
dmap = dict(zip(tt.column("feed_id").to_numpy().tolist(), ((tt.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702).tolist()))


def nd(s):
    f, v = ndcg_per_feed(fid, s, y)
    return f, v


f0, _ = nd(ours["nn_cv_e12s4"])
day = np.array([dmap[int(x)] for x in f0])
for n, s in list(ours.items()) + list(fr.items()):
    print(f"{n:22s} val {nd(s)[1].mean():.5f}", flush=True)
O4 = sum(ours.values())
print(f"ours4 (eq_n4)          val {nd(O4)[1].mean():.5f}")
for n, s in fr.items():
    print(f"corr z: {n} с e12s4 {np.corrcoef(s, ours['nn_cv_e12s4'])[0, 1]:.3f}, с s36 {np.corrcoef(s, ours['nn_pair12_s36'])[0, 1]:.3f}, "
          f"с ours4 {np.corrcoef(s, O4)[0, 1]:.3f}")
b0 = nd(O4)[1]
FB = fr["n5_all_e12"] + fr["n5_cv_e12"] + fr["n5_stale_e12"]
for nm, s in (("ours4 + friend_blend(1 из 5)", O4 + fr["blend_n5_stale_all"]),
              ("ours4 + 2*friend_blend", O4 + 2 * fr["blend_n5_stale_all"]),
              ("ours4 + 3 сети друга (4:3)", O4 + FB),
              ("ours4 + 4/3*3 сети друга (равно)", O4 + FB * 4 / 3)):
    d = nd(s)[1] - b0
    print(f"{nm:34s} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f}); "
          f"уровень {nd(s)[1].mean():.5f}", flush=True)
