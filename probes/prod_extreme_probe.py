"""Товар, который голова ранкера ставит последним в ленте, в случайных лентах кликают в ~3 раза чаще среднего (val 0.040 против 0.014).
Новая ли это информация поверх ансамбля? Post-hoc: s' = z(eq6) + Σ β_k · [место по prod снизу = k-я корзина] (+ сверху), подбор на одном дне, проверка на другом.
prod — среднее z-скоров головы ранкера шести сетей eq6 (папки prod/). Плюс описание «нижнего» товара: ранг по eq6, холодный, f1..f5, сходство с историей нет."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
zrun, dmap = g["zrun"], g["dmap"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
NETS = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37", "nn_pair24_s38", "nn_pair12_s39", "nn_pair12_imlp_s45", "nn_cv_imlp_s46"]
EQ6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
b = zrun(EQ6[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in EQ6) / len(EQ6)
pz = []
for n in NETS:
    p = R / n / "prod" / "val_pred.parquet"
    if not p.exists():
        print("нет prod у", n)
        continue
    t = pq.read_table(p, columns=["feed_id", "item_id", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    assert np.array_equal(t.item_id.values, b.item_id.values)
    gg = t.groupby("feed_id").score
    pz.append(((t.score - gg.transform("mean")) / (gg.transform("std") + 1e-9)).values)
    print(f"prod {n}: есть", flush=True)
b["pr"] = np.mean(pz, 0)
b["y"] = b.target > 0
b["L"] = b.groupby("feed_id").s.transform("size")
b["rb"] = b.groupby("feed_id").pr.rank(ascending=True, method="first") - 1   # 0 = самый нижний по prod
b["rt"] = b.groupby("feed_id").pr.rank(ascending=False, method="first") - 1  # 0 = верхний
b["rs"] = b.groupby("feed_id").s.rank(ascending=False, method="first") - 1
day = b.feed_id.map(dmap).values
avg = b.y.mean()
print(f"\nсредний CTR {avg:.4f}")
for k in range(5):
    m = b.rb == k
    print(f"  нижний по prod #{k}: CTR {b.y[m].mean():.4f} (×{b.y[m].mean() / avg:.2f}); его место по eq6 (отн.) медиана {(b.rs[m] / (b.L[m] - 1)).median():.2f}; "
          f"z(eq6) ср {b.s[m].mean():+.2f}, prod z ср {b.pr[m].mean():+.2f}", flush=True)
m = b.rt == 0
print(f"  верхний по prod: CTR {b.y[m].mean():.4f} (×{b.y[m].mean() / avg:.2f}); место по eq6 медиана {(b.rs[m] / (b.L[m] - 1)).median():.2f}", flush=True)
# калибровка: CTR нижнего по prod в разрезе места по eq6 против CTR прочих товаров с тем же местом по eq6
b["rsq"] = np.minimum((b.rs / (b.L - 1).clip(lower=1) * 5).astype(int), 4)
bot = b.rb == 0
print("  CTR по квинтилям места eq6: нижний по prod / прочие")
print("   " + " | ".join(f"q{k}: {b.y[bot & (b.rsq == k)].mean():.4f} / {b.y[~bot & (b.rsq == k)].mean():.4f} (n {int((bot & (b.rsq == k)).sum())})" for k in range(5)), flush=True)
# z-скор prod: связь с кликом поверх eq6 — непрерывно (prod низкий) и по крайним местам
fid, y = b.feed_id.values, b.target.values
f0, v0 = ndcg_per_feed(fid, b.s.values, y)
d0 = np.array([dmap[int(x)] for x in f0])
feats = {
    "низ#0": (b.rb == 0).values.astype(float),
    "низ#1-2": ((b.rb >= 1) & (b.rb <= 2)).values.astype(float),
    "низ#3-9": ((b.rb >= 3) & (b.rb <= 9)).values.astype(float),
    "верх#0": (b.rt == 0).values.astype(float),
    "-prod": -b.pr.values,
    "|prod|": np.abs(b.pr.values),
}
grid = [-0.3, 0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0]
print("\npost-hoc поверх eq6 (одна добавка за раз, подбор β на дне, проверка на другом):", flush=True)
for nm, x in feats.items():
    tab = {bt: ndcg_per_feed(fid, b.s.values + bt * x, y)[1] for bt in grid}
    out = []
    for tr, te in ((16, 18), (18, 16)):
        best = max(tab, key=lambda k: tab[k][d0 == tr].mean())
        dd = tab[best][d0 == te] - v0[d0 == te]
        out.append(f"β {best} на д{tr} → д{te} {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}")
    allb = max(tab, key=lambda k: tab[k].mean())
    print(f"  {nm:8s} " + " | ".join(out) + f" | лучший на всём val β {allb}: {(tab[allb] - v0).mean():+.4f}", flush=True)
