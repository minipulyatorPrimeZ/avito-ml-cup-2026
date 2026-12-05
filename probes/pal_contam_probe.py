# -*- coding: utf-8 -*-
"""21.11 аудит: загрязнён ли основной скор сети «предпочтением ранкера», которое не переносится на случайный порядок.

H18: на лентах ранкера первые ~20 мест получают ×2.7 кликов сверх нашего скора и просмотра; в случайном порядке это почти не стоит
(оракул K' +0.002), а голова ранкера, добавленная к скору, на K' вредна (−0.0018). PAL поглощает только общую для всех товаров кривую b(pos);
если часть «бонуса верха» зависит от товара, основной скор учится и ей — тогда вычитание головы (t < 0) улучшит случайный порядок.
Скор = z(бленд скоров) + t * z(бленд голов ранкера). Судьи: val (настоящие случайные ленты, по дням), K' на OOF (IPS 1/(a*c)).
Прогноз (записан до запуска): загрязнение есть, если оптимум t* < 0 и выигрыш ≥ +0.0005 на val и на K' одновременно.
    python3.10 pal_contam_probe.py [nets]
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:/avitoTech/tmp/fable")
import i_judge as J  # noqa: E402

R = Path(r"D:/avitoTech/competition/runs")
VA = Path(r"D:/avitoTech/competition/competition/val/impressions")
TS = [-0.6, -0.4, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]


def val_part(nets):
    v0 = pq.read_table(R / nets[0] / "val_pred.parquet").to_pandas()
    o = np.lexsort((v0.item_id.values, v0.feed_id.values))
    fid = v0.feed_id.values[o]; y = v0.target.values[o].astype(np.int8)
    st = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1]; n = np.diff(np.r_[st, len(fid)]); gid = np.repeat(np.arange(len(st)), n)
    key = v0.feed_id.values.astype(np.int64) * (1 << 32) + v0.item_id.values

    def load(p):
        t = pq.read_table(p).to_pandas()
        assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, key), p
        return J.feed_z(t.score.values[o], gid, n)
    zs = J.feed_z(sum(load(R / x / "val_pred.parquet") for x in nets), gid, n)
    zp = J.feed_z(sum(load(R / x / "prod" / "val_pred.parquet") for x in nets), gid, n)
    pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npos = np.bincount(pg, minlength=len(n))
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)
    vt = pq.read_table(str(VA), columns=["feed_id", "timestamp"]).to_pandas()
    vday = (vt.timestamp.values.astype(np.int64) + 3 * 3600) // 86400 - 20702
    oo = np.argsort(vt.feed_id.values); day = vday[oo][np.searchsorted(vt.feed_id.values[oo], fid[st])]
    base = np.bincount(pg, J.pos_disc(zs, y, gid, st, pidx), len(n)) / idcg
    print(f"val: лент {len(n)}, уровень t=0 {base.mean():.5f}, corr(z_s, z_prod) {np.corrcoef(zs, zp)[0, 1]:.3f}")
    for t in TS:
        d = np.bincount(pg, J.pos_disc(zs + t * zp, y, gid, st, pidx), len(n)) / idcg - base
        print(f"  t {t:+.2f}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}   д16 {d[day == 16].mean():+.5f}  д18 {d[day == 18].mean():+.5f}")


def oof_part(nets):
    import os
    os.environ.setdefault("X", "")
    sys.path.insert(0, r"D:/avitoTech/tmp")
    import oracle_ranker as O
    base = np.load(r"D:/avitoTech/tmp/fable/cache/i_base.npz")
    y = base["y"]; pos = base["pos"].astype(np.int64); n = base["n"]; q = base["q"]
    F = len(n); st = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
    maxpos = np.zeros(F, np.int64); np.maximum.at(maxpos, gid, pos); fe = np.minimum(maxpos[gid] - pos, 6)
    pb = np.searchsorted(J.EDGES, pos, side="right") - 1; NB = len(J.EDGES) - 1
    m = (q > 0.9)[gid]; yy = y[m].astype(float); a = np.ones(NB); c = np.ones(7)
    for _ in range(60):
        a = np.bincount(pb[m], yy, NB) / np.bincount(pb[m], c[fe[m]], NB)
        c = np.bincount(fe[m], yy, 7) / np.bincount(fe[m], a[pb[m]], 7); c /= c[6]
    a = a / a[0]
    zs = J.feed_z(sum(J.feed_z(J.net_scores(x, base), gid, n) for x in nets), gid, n)
    zp = J.feed_z(sum(J.feed_z(O.prod_scores(x, base), gid, n) for x in nets), gid, n)
    pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npos = np.bincount(pg, minlength=F)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)
    lbin = np.searchsorted(J.LB, n, side="right") - 1
    h = np.histogram(base["test_ln"], J.LB)[0] / len(base["test_ln"])
    u = base["uid"].astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
    _, cl = np.unique(u, return_inverse=True)
    for nm, mask, w in (("K' лент ранкера (1/(a*c))", q < 0.5, 1.0 / (a[pb[pidx]] * c[fe[pidx]])),
                        ("R случайные ленты (без весов)", q > 0.9, np.ones(len(pidx)))):
        hs = np.bincount(lbin[mask], minlength=len(J.LB) - 1) / mask.sum()
        af = (h / np.maximum(hs, 1e-9))[lbin] * mask if nm.startswith("K") else mask.astype(float)
        den = np.bincount(pg, w, F) / np.maximum(npos, 1) * af
        d0 = J.pos_disc(zs, y, gid, st, pidx)
        lvl = (np.bincount(pg, w * d0, F) / idcg * af).sum() / den.sum()
        print(f"{nm}: уровень t=0 {lvl:.5f}")
        for t in TS:
            dd = np.bincount(pg, w * (J.pos_disc(zs + t * zp, y, gid, st, pidx) - d0), F) / idcg * af
            est, se = J.clustered(dd, cl, cl.max() + 1, den.sum())
            print(f"  t {t:+.2f}: {est:+.5f} ± {se:.5f}")


if __name__ == "__main__":
    nets = (sys.argv[1] if len(sys.argv) > 1 else "nn_pair12_imlp_s45,nn_pair12_imlp_s47,nn_cv_imlp_s46,nn_cv_imlp_s48").split(",")
    print("сети:", "+".join(nets))
    val_part(nets)
    oof_part(nets)
