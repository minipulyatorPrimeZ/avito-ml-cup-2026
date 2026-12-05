"""Карта потерь eq6_f32 по холодным/знакомым позитивам (P3): NDCG ленты, ранг позитива среди своих групп, доля холодных кандидатов выше позитива.
Позитив холодный: как ранжирует его ансамбль среди холодных и среди знакомых кандидатов ленты."""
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
    t = pq.read_table(f, columns=["feed_id", "item_id", "f4", "f5"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2].astype(np.float32) == 0
    fr.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                            "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(), "cold": cold,
                            "f4": t.column("f4").combine_chunks().flatten().to_numpy(),
                            "f5": t.column("f5").combine_chunks().flatten().to_numpy()}))
cm = pd.concat(fr).groupby(["feed_id", "item_id"], as_index=False).agg(cold=("cold", "max"), f4=("f4", "mean"), f5=("f5", "mean"))
EQ6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
b = zrun(EQ6[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in EQ6)
b = b.merge(cm, on=["feed_id", "item_id"], how="left")
assert b.cold.notna().all()
f, v = ndcg_per_feed(b.feed_id.values, b.s.values, b.target.values)
nd = pd.Series(v, index=f)
pos = b[b.target > 0]
pcold = pos.groupby("feed_id").cold.mean()
print(f"лент {len(nd)}; NDCG все {nd.mean():.4f}; позитив только знакомый {nd[pcold.reindex(nd.index) == 0].mean():.4f} (доля лент {(pcold == 0).mean():.3f}); "
      f"только холодный {nd[pcold.reindex(nd.index) == 1].mean():.4f} (доля {(pcold == 1).mean():.3f}); смешанные {nd[(pcold.reindex(nd.index) > 0) & (pcold.reindex(nd.index) < 1)].mean():.4f}", flush=True)
# ранги
b["r_all"] = b.groupby("feed_id").s.rank(ascending=False, method="average")
b["r_grp"] = b.groupby(["feed_id", "cold"]).s.rank(ascending=False, method="average")
b["n_grp"] = b.groupby(["feed_id", "cold"]).s.transform("size")
b["n_all"] = b.groupby("feed_id").s.transform("size")
pp = b[b.target > 0]
for c, nm in ((False, "знакомый позитив"), (True, "холодный позитив")):
    x = pp[pp.cold == c]
    above_other = (x.r_all - x.r_grp)  # кандидатов другой группы выше позитива
    print(f"{nm}: n {len(x)}, медиана ранга {x.r_all.median():.0f} из {x.n_all.median():.0f}; отн. ранг в своей группе {((x.r_grp - 1) / (x.n_grp - 1).clip(lower=1)).mean():.3f}; "
          f"в чужой группе выше него в среднем {above_other.mean():.1f}", flush=True)
# холодные по возрасту f4: насколько хорошо ранжируются молодые/старые холодные позитивы
x = pp[pp.cold]
q = np.quantile(x.f4, [1 / 3, 2 / 3])
for lo, hi, nm in ((-1, q[0], "молодые"), (q[0], q[1], "средние"), (q[1], 2, "старые")):
    m = (x.f4 > lo) & (x.f4 <= hi)
    print(f"  холодный позитив, {nm} (f4 {x.f4[m].mean():.2f}): отн. ранг в ленте {((x.r_all[m] - 1) / (x.n_all[m] - 1).clip(lower=1)).mean():.3f}", flush=True)
# доля холодных среди всех кандидатов и среди позитивов по f4
for nm, grp in (("кандидаты", b), ("позитивы", pp)):
    print(f"  {nm}: доля холодных {grp.cold.mean():.3f}; f4 холодных {grp.f4[grp.cold].mean():.3f}, знакомых {grp.f4[~grp.cold].mean():.3f}; "
          f"f5 холодных {grp.f5[grp.cold].mean():.3f}, знакомых {grp.f5[~grp.cold].mean():.3f}", flush=True)
