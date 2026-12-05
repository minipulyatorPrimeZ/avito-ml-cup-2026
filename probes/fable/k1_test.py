# -*- coding: utf-8 -*-
"""k1: проверки k_covis_seq.py.
 (1) файлы OOF train: размеры, ev < длины истории, дни <= 4 без пар, покрытие и доля позитивов по группам дней;
 (2) сверка с прототипом h11 на val: индекс P3 с --anon (как в h11: все анонимные ленты — отдельные истории), сырые счётчики пар;
 (3) чувствительность к утечке: строки train дней 5–8 по «грязному» индексу P3 против чистого P1 из файла."""
import os, sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k_covis_seq as ks
cv = ks.cv
t0 = time.time()
train = ks.parts(ks.DATA, "train"); val = ks.parts(ks.DATA, "val")
OUT = Path(r"D:\avitoTech\feats\covis_seq")


def cand_table(f):
    t = pq.read_table(f, columns=["item_id", "history__item_id", "target", "timestamp"])
    coff, c = cv.lists(t.column("item_id")); hoff, h = cv.lists(t.column("history__item_id"))
    y = t.column("target").combine_chunks().flatten().to_numpy(zero_copy_only=False) > 0
    d = cv.day_of(t.column("timestamp").to_numpy())
    return coff, c, hoff, h, y, d


print("=== (1) файлы OOF train")
agg = {}
for k in (0, 16, 32, 48):
    f = train[k]; z = np.load(OUT / "train" / (f.name + ".npz"))
    coff, c, hoff, h, y, d = cand_table(f)
    ptr, ev, vn, vf = z["ptr"], z["ev"], z["vn"].astype(np.float32), z["vf"].astype(np.float32)
    assert len(ptr) == len(c) + 1 and ptr[-1] == len(ev) == len(vn) == len(vf)
    assert np.isfinite(vn).all() and np.isfinite(vf).all() and (vn >= 0).all() and ((vn > 0) | (vf > 0)).all()
    nc = np.diff(coff); feed = np.repeat(np.arange(len(nc)), nc); npair = np.diff(ptr)
    cid = np.repeat(np.arange(len(c)), npair)
    assert (ev < np.diff(hoff)[feed][cid]).all(), "ev вне истории"
    assert (np.diff(ev.astype(int))[cid[1:] == cid[:-1]] > 0).all(), "ev не по возрастанию"
    dc = d[feed]
    assert npair[dc <= 4].sum() == 0, "у строк дней <= 4 есть пары"
    hasn = np.bincount(cid, vn > 0, len(c)) > 0
    for nm, m in [("дни 0–4", dc <= 4), ("дни 5–8", (dc >= 5) & (dc <= 8)), ("дни 11–13", dc >= 11)]:
        a = agg.setdefault(nm, np.zeros(8))
        a += [m.sum(), (npair[m] > 0).sum(), hasn[m].sum(), y[m].sum(), (y & m & (npair > 0)).sum(), (y & m & hasn).sum(), npair[m].sum(), 0]
    print(f" файл {k}: кандидатов {len(c):,}, пар {len(ev):,} ({len(ev) / len(c):.2f} на кандидата), размер {(OUT / 'train' / (f.name + '.npz')).stat().st_size / 1e6:.2f} МБ; vn max {vn.max():.2f}, vf max {vf.max():.2f}")
for nm, a in agg.items():
    print(f" {nm:10s}: кандидатов {int(a[0]):,}; со связью {a[1] / a[0]:.4f}, near {a[2] / a[0]:.4f}; позитивов со связью {a[4] / max(a[3], 1):.4f}, near {a[5] / max(a[3], 1):.4f}; "
          f"CTR: все {a[3] / a[0]:.4f}, связь {a[4] / max(a[1], 1):.4f}, near {a[5] / max(a[2], 1):.4f}")

print("=== (2) сверка с h11 на val (индекс P3, --anon)", flush=True)
meta = ks.load_meta(train)
ix = ks.SeqIndex(meta, train, 99, anon=True)
nitem = np.diff(ix.indptr)
z = np.load(r"D:\avitoTech\tmp\fable\cache\h11_seq.npz"); keys = z["keys"]; M = z["M"].astype(np.int64)
hc = np.zeros(ix.nmax, np.int64); ci = z["cnt_items"]; hc[ci[ci < ix.nmax]] = z["cnt_vals"][ci < ix.nmax]
print(" счётчики вхождений товаров совпали с h11:", np.array_equal(hc[1:], nitem[1:]), flush=True)
SH = 27; tot = np.zeros(8)
for f in val[:16]:
    coff, c, hoff, h, y, d = cand_table(f)
    ptr, ev, vn, vf = ks.run(ix, hoff, h, coff, c)
    nc = np.diff(coff); feed = np.repeat(np.arange(len(nc)), nc); cid = np.repeat(np.arange(len(c)), np.diff(ptr))
    cc = c[cid]; hh = h[hoff[feed[cid]] + ev]
    nrm = np.sqrt((nitem[cc] + 5.0) * (nitem[hh] + 5.0)) / 1000
    scale = np.maximum(nitem[cc] / ks.CAP, 1.0)        # у товаров с n > CAP счёт — оценка по подвыборке
    Nn = np.expm1(vn.astype(np.float64)) * nrm; Nf = np.expm1(vf.astype(np.float64)) * nrm
    k = (cc << SH) | hh; j = np.searchsorted(keys, k); j[j >= len(keys)] = 0; g = keys[j] == k
    Pn = np.where(g, M[j, 0] + M[j, 2], 0); Pf = np.where(g, M[j, 1] + M[j, 3], 0)
    ex = scale == 1.0
    tot += [len(k), g.sum(), ex.sum(), (np.abs(Nn - Pn)[ex] > 0.02).sum(), (np.abs(Nf - Pf)[ex] > 0.02).sum(), (~ex).sum(),
            np.abs(Nn - Pn)[~ex].sum() / max(Pn[~ex].sum(), 1) * (~ex).sum(), 0]
    # обратная проверка: все пары h11 этой части val найдены у меня
    allk = np.unique(np.concatenate([((c[coff[r]:coff[r + 1]][:, None] << SH) | np.unique(h[hoff[r]:hoff[r + 1]])[None, :]).ravel() for r in range(len(nc))]))
    jj = np.searchsorted(keys, allk); jj[jj >= len(keys)] = 0; inh = allk[keys[jj] == allk]
    tot[7] += len(np.setdiff1d(inh, np.unique(k)))
print(f" пар (кандидат, событие) у меня {int(tot[0]):,}; из них есть в h11 {int(tot[1]):,}; пар h11, которых нет у меня: {int(tot[7])}")
print(f" точные (n_c <= CAP): {int(tot[2]):,}; расхождений near {int(tot[3])}, far {int(tot[4])};  с подвыборкой (n_c > CAP): {int(tot[5]):,}, отн. ошибка near {tot[6] / max(tot[5], 1):.3f}")

print("=== (3) чувствительность к утечке: строки дней 5–8 файла 0, «грязный» индекс P3 против чистого P1", flush=True)
f = train[0]; coff, c, hoff, h, y, d = cand_table(f)
rows = np.nonzero((d >= 5) & (d <= 8))[0]
t = pq.read_table(f, columns=["item_id", "history__item_id"])
ho2, h2 = cv.lists(t.column("history__item_id"), rows); co2, c2 = cv.lists(t.column("item_id"), rows)
ptr, ev, vn, vf = ks.run(ix, ho2, h2, co2, c2)
pos = cv.flat_positions(coff, rows); yy = y[pos]
has = np.diff(ptr) > 0; hasn = np.bincount(np.repeat(np.arange(len(c2)), np.diff(ptr)), vn > 0, len(c2)) > 0
zc = np.load(OUT / "train" / (f.name + ".npz")); p0 = np.diff(zc["ptr"])[pos] > 0
hn0 = (np.bincount(np.repeat(np.arange(len(c)), np.diff(zc["ptr"])), zc["vn"] > 0, len(c)) > 0)[pos]
print(f" грязный P3: связь у {has.mean():.4f} строк и {has[yy].mean():.4f} позитивов; near: {hasn.mean():.4f} / {hasn[yy].mean():.4f}; CTR near {yy[hasn].mean():.4f} против {yy.mean():.4f}")
print(f" чистый  P1: связь у {p0.mean():.4f} строк и {p0[yy].mean():.4f} позитивов; near: {hn0.mean():.4f} / {hn0[yy].mean():.4f}; CTR near {yy[hn0].mean():.4f} против {yy.mean():.4f}")
print("сек", round(time.time() - t0))
