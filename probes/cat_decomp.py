# -*- coding: utf-8 -*-
"""22.11: где выигрывает голова ранкера — выбор категории или порядок внутри категории (val, случайный порядок).

Для каждого набора сетей (бленд z-score) на val:
  NDCG        — как есть;
  CAT         — категории в порядке модели (по максимуму скора в категории), внутри категории — оракул (позитивы первыми, потом скор):
                качество выбора категории;
  WIN         — категория клика первой (оракул категорий: категории с позитивом выше остальных, между собой по модели), внутри — модель:
                качество порядка внутри категории;
  ранг категории клика (среди категорий ленты по максимуму скора), доля «категория клика первая», ранг клика внутри своей категории.
Парные разности A − B по лентам с ошибкой (кластер — пользователь), по дням 16 / 18.
    python3.10 cat_decomp.py far_imlp far_nohead
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RUNS = Path(r"D:/avitoTech/competition/runs"); VAL = Path(r"D:/avitoTech/competition/competition/val/impressions")
A = sys.argv[1].split(","); B = sys.argv[2].split(",")

fid, iid, cat, ts, uid = [], [], [], [], []
for f in sorted(glob.glob(str(VAL / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "item_id", "category_id", "timestamp", "user_id"])
    it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    fid.append(np.repeat(t.column("feed_id").to_numpy(), ln)); iid.append(it.flatten().to_numpy())
    cat.append(t.column("category_id").combine_chunks().flatten().to_numpy())
    ts.append(np.repeat(t.column("timestamp").to_numpy(), ln)); uid.append(np.repeat(t.column("user_id").to_numpy(), ln))
key = np.concatenate(fid).astype(np.int64) * (1 << 32) + np.concatenate(iid); cat = np.concatenate(cat).astype(np.int64)
ts = np.concatenate(ts).astype(np.int64); uid = np.concatenate(uid).astype(np.int64)
ok = np.argsort(key); ks = key[ok]

t0 = pq.read_table(RUNS / A[0] / "val_pred.parquet").to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o].astype(np.float64)
ix = np.searchsorted(ks, k0[o]); assert np.array_equal(ks[ix], k0[o])
c = cat[ok][ix]; day = (ts[ok][ix] + 3 * 3600) // 86400 - 20702; u = uid[ok][ix]
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
fday = day[st]; fu = u[st].copy(); an = fu == 0; fu[an] = -np.arange(1, an.sum() + 1); _, cl = np.unique(fu, return_inverse=True)
npos = np.bincount(g, y, F)
# группа (лента, категория)
gc_key = g.astype(np.int64) * (1 << 31) + c
_, gc = np.unique(gc_key, return_inverse=True); NG = gc.max() + 1
gc_has = np.bincount(gc, y, NG) > 0
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max() + 1) + 2.0))]; idcg = cum[npos.astype(np.int64)]


def zsum(runs):
    s = 0.0
    for r in runs:
        t = pq.read_table(RUNS / r / "val_pred.parquet").to_pandas()
        if not np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0):
            raise SystemExit("порядок строк не совпал: " + r)
        x = t.score.values[o].astype(np.float64); mu = np.bincount(g, x) / n; v = np.bincount(g, (x - mu[g]) ** 2) / n
        s = s + (x - mu[g]) / (np.sqrt(v[g]) + 1e-9)
    return s


def ndcg_from_order(od):
    r = np.empty(len(od), np.int64); r[od] = np.arange(len(od)) - st[g[od]]
    d = np.where(y > 0, 1.0 / np.log2(r + 2.0), 0.0)
    v = np.bincount(g, d, F) / np.maximum(idcg, 1e-9)
    return np.where(npos > 0, v, 1.0)


def metrics(s):
    cmax = np.full(NG, -1e18); np.maximum.at(cmax, gc, s)
    # NDCG как есть: сортировка по -s, при равенстве позитив ниже
    nd = ndcg_from_order(np.lexsort((y, -s, g)))
    # CAT: категории по модели (-cmax), внутри — позитивы первыми, затем скор
    nd_cat = ndcg_from_order(np.lexsort((-s, -y, -cmax[gc], g)))
    # WIN: категории с позитивом первыми (между собой по модели), внутри — модель (позитив ниже при ничьей)
    nd_win = ndcg_from_order(np.lexsort((y, -s, -cmax[gc], -gc_has[gc].astype(float), g)))
    # ранг категории клика: среди категорий ленты по cmax (1 = первая); берём лучшую из категорий с кликом
    fg = np.bincount(gc, minlength=NG)  # размер
    gfe = np.zeros(NG, np.int64); gfe[gc] = g
    oc = np.lexsort((-cmax, gfe)); rk = np.empty(NG, np.int64)
    gst = np.r_[0, np.flatnonzero(gfe[oc][1:] != gfe[oc][:-1]) + 1]; gn = np.diff(np.r_[gst, NG])
    rk[oc] = np.arange(NG) - np.repeat(gst, gn)
    best_rank = np.full(F, 10 ** 9); np.minimum.at(best_rank, gfe[gc_has], rk[gc_has])
    return nd, nd_cat, nd_win, best_rank


def pair(xa, xb, mask):
    dlt = (xa - xb)[mask]; cc = cl[mask]; m = dlt.mean(); r = np.bincount(cc, dlt - m)
    return m, np.sqrt((r ** 2).sum()) / mask.sum()


sA, sB = zsum(A), zsum(B)
mA, mB = metrics(sA), metrics(sB)
has = npos > 0
print("A =", "+".join(A), " B =", "+".join(B), f" лент {F}, с кликом {has.sum()}")
for nm, i in (("NDCG как есть", 0), ("CAT: выбор категории (внутри — оракул)", 1), ("WIN: порядок внутри (категория — оракул)", 2)):
    line = f"{nm:44s} A {mA[i][has].mean():.5f}  B {mB[i][has].mean():.5f}"
    for dd, dm in (("все", has), ("д16", has & (fday == 16)), ("д18", has & (fday == 18))):
        m, se = pair(mA[i], mB[i], dm); line += f" | {dd} {m:+.5f} ± {se:.5f}"
    print(line)
ra, rb = mA[3][has].astype(float), mB[3][has].astype(float)
print(f"категория клика первая: A {np.mean(ra == 0):.4f}  B {np.mean(rb == 0):.4f};  средний ранг категории клика A {ra.mean():.3f}  B {rb.mean():.3f};"
      f"  1/(ранг+1) A {np.mean(1 / (ra + 1)):.4f}  B {np.mean(1 / (rb + 1)):.4f}")
