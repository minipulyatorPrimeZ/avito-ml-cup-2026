"""Смесь семейств с весом, зависящим от ленты: s = (1 − w(g))·zT + w(g)·zP, g — корзина длины истории / доли холодных / числа кандидатов.
zT = z-сумма 2 трансформеров eq6_f32 (нормированная), zP = z-сумма 4 pair. w подбирается по сетке на одном дне, проверяется на другом (16 → 18, 18 → 16).
Сравнение с равной смесью eq6 (w = 0.5 по z-сумме двух семейств, как в eq6: трансформеры ×2)."""
import runpy
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
zrun, cs_val, dmap = g["zrun"], g["cs_val"], g["dmap"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
hl, nc = {}, {}
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "history__item_id", "item_id"])
    h = np.diff(t.column("history__item_id").combine_chunks().offsets.to_numpy())
    n = np.diff(t.column("item_id").combine_chunks().offsets.to_numpy())
    for fid, a, b in zip(t.column("feed_id").to_numpy(), h, n):
        hl[int(fid)], nc[int(fid)] = int(a), int(b)

TR = ["nn_cv_e12s3_f32", "nn_cv_e12s4_f32"]
PA = ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
base = zrun(TR[0])[["feed_id", "item_id", "target"]].copy()
zt = sum(zrun(r).z.values for r in TR)
zp = sum(zrun(r).z.values for r in PA)
fid = base.feed_id.values
y = base.target.values


def renorm(z):
    s = pd.Series(z).groupby(fid)
    return (z - s.transform("mean").values) / (s.transform("std").values + 1e-9)


zt, zp = renorm(zt), renorm(zp)
ff, v_eq = ndcg_per_feed(fid, zt + zp, y)
ff = ff.astype(np.int64)
day = np.array([dmap[int(x)] for x in ff])
print(f"равная смесь семейств (z-норм.) {v_eq.mean():.5f}", flush=True)
_, vt = ndcg_per_feed(fid, zt, y)
_, vp = ndcg_per_feed(fid, zp, y)
feats = {
    "длина истории": np.array([hl[int(x)] for x in ff]),
    "доля холодных (P3)": np.array([cs_val[int(x)] for x in ff]),
    "число кандидатов": np.array([nc[int(x)] for x in ff]),
}
W = np.linspace(0.0, 1.0, 11)
for nm, gv in feats.items():
    qs = np.quantile(gv, [0.2, 0.4, 0.6, 0.8])
    gb = np.digitize(gv, qs)
    d = vt - vp
    print(f"\n{nm}: корзины (квинтили) — трансформер − pair по лентам:", " ".join(
        f"[{gv[gb == k].min()}–{gv[gb == k].max()}] {d[gb == k].mean():+.4f}" if nm != "доля холодных (P3)"
        else f"[{gv[gb == k].mean():.2f}] {d[gb == k].mean():+.4f}" for k in range(5)), flush=True)
    # NDCG по сетке w для каждой корзины: считаем поленточно
    gb_row = pd.Series(dict(zip(ff, gb))).reindex(fid).values
    tab = np.zeros((len(W), len(ff)))
    for i, w in enumerate(W):
        _, v = ndcg_per_feed(fid, (1 - w) * zt + w * zp, y)
        tab[i] = v
    for tr_day, te_day in ((16, 18), (18, 16)):
        best = [W[np.argmax(tab[:, (gb == k) & (day == tr_day)].mean(1))] for k in range(5)]
        sel = np.array([tab[W.tolist().index(best[k]), j] for j, k in enumerate(gb)])
        m = day == te_day
        dd = sel[m] - v_eq[m]
        print(f"  веса по дню {tr_day} {best} → день {te_day}: к равной смеси {dd.mean():+.4f} ± {dd.std() / np.sqrt(m.sum()):.4f}", flush=True)
    glob_best = W[np.argmax(tab.mean(1))]
    print(f"  глобальный лучший w {glob_best} (оптимистично): {tab.mean(1).max():.5f}", flush=True)
