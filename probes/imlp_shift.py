"""Сдвиг или суждение? Дальний val, ансамбли 3 сидов (z-сумма): (1) средняя разница z холодных и знакомых кандидатов в ленте;
(2) NDCG базы и башни с добавкой c·cold (c — сетка): если у базы есть свой оптимум c > 0, часть выигрыша башни — простой сдвиг;
(3) порядок внутри групп: NDCG только среди холодных кандидатов (ленты с холодным позитивом) и только среди знакомых (со знакомым)."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
zrun = g["zrun"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
CV = Path(r"D:\avitoTech\feats\covis_nn")
fr = []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    it = t.column("item_id").combine_chunks().flatten().to_numpy()
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x2"][:, 2].astype(np.float32) == 0
    fid = np.repeat(t.column("feed_id").to_numpy(), np.diff(off))
    fr.append(pd.DataFrame({"feed_id": fid, "item_id": it, "cold": cold}))
cm = pd.concat(fr).groupby(["feed_id", "item_id"], as_index=False).cold.max()
B = ["far_f32", "far_f32_s22", "far_f32_s23"]
I = ["far_imlp", "far_imlp_s22", "far_imlp_s23"]
base = zrun(B[0])[["feed_id", "item_id", "target"]].copy()
base["zb"] = sum(zrun(r).z.values for r in B)
base["zi"] = sum(zrun(r).z.values for r in I)
base = base.merge(cm, on=["feed_id", "item_id"], how="left")
assert base.cold.notna().all()
c = base.cold.values.astype(np.float64)
for col in ("zb", "zi"):
    g_ = base.groupby("feed_id")
    dc = (base[col] * c).groupby(base.feed_id).sum() / np.maximum(g_.cold.sum(), 1)
    dw = (base[col] * (1 - c)).groupby(base.feed_id).sum() / np.maximum((1 - base.cold).groupby(base.feed_id).sum(), 1)
    mix = (g_.cold.mean() > 0) & (g_.cold.mean() < 1)
    print(f"{col}: средний z холодных − знакомых в ленте {(dc - dw)[mix].mean():+.3f}", flush=True)
print("NDCG с добавкой c·cold (z-сумма 3 сетей):")
for cc in (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2):
    out = []
    for col in ("zb", "zi"):
        f, v = ndcg_per_feed(base.feed_id.values, base[col].values + cc * c, base.target.values)
        out.append(v.mean())
    print(f"  c {cc:+.1f}: база {out[0]:.5f} | башня {out[1]:.5f} | разница {out[1] - out[0]:+.4f}", flush=True)
# порядок внутри групп
pos_cold = base[base.target > 0].groupby("feed_id").cold.mean()
for nm, keep, feeds in (("только холодные кандидаты, ленты с холодным позитивом", c == 1, pos_cold[pos_cold > 0].index),
                        ("только знакомые кандидаты, ленты со знакомым позитивом", c == 0, pos_cold[pos_cold == 0].index)):
    sub = base[keep & base.feed_id.isin(feeds).values]
    r = []
    for col in ("zb", "zi"):
        f, v = ndcg_per_feed(sub.feed_id.values, sub[col].values, sub.target.values)
        r.append(pd.Series(v, index=f))
    d = r[1] - r[0]
    print(f"{nm}: база {r[0].mean():.5f}, башня {r[1].mean():.5f}, разница {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (лент {len(d)})", flush=True)
