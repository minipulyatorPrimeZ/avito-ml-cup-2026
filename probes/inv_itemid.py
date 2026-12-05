# -*- coding: utf-8 -*-
"""22.11 опись данных: несёт ли номер item_id время создания объявления (точнее f4)?
1) val: Спирмен item_id с f4 по всем кандидатам и внутри (ленты); монотонность «первое появление товара во времени» против item_id (train, 16 файлов).
2) Калибровка ансамбля eq_L8b по ранговому положению item_id внутри ленты и по «возрасту по id» внутри корзин f4; post-hoc.
    python3.10 inv_itemid.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

DATA = Path(r"D:\avitoTech\competition\competition")


def L(col):
    a = col.combine_chunks()
    return a.offsets.to_numpy(), a.flatten().to_numpy()


# первое появление товара в train (16 файлов) — время
first = {}
rows = []
for f in sorted(glob.glob(str(DATA / "train" / "impressions" / "*.parquet")))[::32]:
    t = pq.read_table(f, columns=["timestamp", "item_id", "f4"])
    co, ci = L(t.column("item_id")); _, f4 = L(t.column("f4"))
    ts = np.repeat(t.column("timestamp").to_numpy(), np.diff(co))
    rows.append(pd.DataFrame({"item": ci, "ts": ts, "f4": f4}))
tr = pd.concat(rows)
g = tr.groupby("item").agg(t0=("ts", "min"), f4min=("f4", "min"), n=("ts", "size")).reset_index()
print(f"train (16 файлов): показов {len(tr):,}, товаров {len(g):,}; item_id от {g.item.min():,} до {g.item.max():,}")
print(f"Спирмен item_id ~ первое появление: {spearmanr(g.item, g.t0).correlation:.3f}; item_id ~ min f4: {spearmanr(g.item, g.f4min).correlation:.3f}")
# товары, впервые появившиеся после дня 2 (вероятно, новые объявления): их id против времени появления
day0 = (g.t0 + 3 * 3600) // 86400 - 20702
new = g[(day0 >= 2) & (g.f4min < 0.05)]
print(f"новые (появились с дня 2, min f4 < 0.05): {len(new):,}; Спирмен id ~ время появления {spearmanr(new.item, new.t0).correlation:.3f}")
q = pd.qcut(new.item, 10, labels=False)
print("децили id новых -> медиана дня появления:", new.groupby(q).t0.median().map(lambda x: round((x + 3 * 3600) / 86400 - 20702, 2)).tolist())
# Спирмен f4 ~ возраст по id внутри показа
tr_s = tr.sample(min(len(tr), 2_000_000), random_state=0)
print(f"показы: Спирмен item_id ~ f4: {spearmanr(tr_s.item, tr_s.f4).correlation:.3f} (минус = больший id моложе)")

# val: калибровка ансамбля по рангу id внутри ленты и внутри (ленты, корзины f4)
D = pd.read_parquet(r"D:\avitoTech\tmp\calib_hist.parquet", columns=["fid", "y", "z", "f4", "cold", "day"])
items = []
for f in sorted(glob.glob(str(DATA / "val" / "impressions" / "*.parquet"))):
    t = pq.read_table(f, columns=["item_id"])
    items.append(L(t.column("item_id"))[1])
D["item"] = np.concatenate(items)
D["id_rk"] = D.groupby("fid").item.rank(pct=True)
D["f4b"] = pd.cut(D.f4, [-0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
D["id_rk_f4"] = D.groupby(["fid", "f4b"], observed=True).item.rank(pct=True)
_, gi = np.unique(D.fid.values, return_inverse=True); F = gi.max() + 1
z = D.z.values; y = D.y.values.astype(float); npos = np.bincount(gi, y, F)
mx = np.full(F, -1e30); np.maximum.at(mx, gi, z); lse = mx + np.log(np.bincount(gi, np.exp(z - mx[gi]), F))
D["exp"] = np.exp(z - lse[gi]) * npos[gi]
print(f"val: Спирмен item_id ~ f4 {spearmanr(D.item, D.f4).correlation:.3f}; внутри ленты (средний) "
      f"{D.groupby('fid').apply(lambda d: spearmanr(d.item, d.f4).correlation if len(d) > 5 else np.nan).mean():.3f}")
for key in ("id_rk", "id_rk_f4"):
    D["b"] = pd.cut(D[key], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    for cold in (0, 1):
        t = D[D.cold == cold].groupby("b", observed=True).agg(n=("y", "size"), fact=("y", "sum"), exp=("exp", "sum"))
        t["f/e"] = (t.fact / t.exp).round(3); t["±"] = (1 / np.sqrt(t.fact.clip(lower=1))).round(3)
        print(f"\n== калибровка по {key} (ранг id в {'ленте' if key == 'id_rk' else '(ленте, корзине f4)'}), cold={cold}\n{t.to_string()}")
