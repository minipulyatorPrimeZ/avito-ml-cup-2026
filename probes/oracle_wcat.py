# -*- coding: utf-8 -*-
"""21.11 (H19, до решения о новой плотной цели): порядок ранкера ВНУТРИ категории.

Наша главная потеря — порядок внутри категории (оракул «правильный порядок внутри категории» 0.69 против 0.39). Голова ранкера учится по
глобальному верху ленты (ListNet, softmax(−ранг/3)) — это в основном раскладка категорий по верху ленты. Вопросы:
 (1) насколько голова воспроизводит порядок ранкера глобально и внутри категории (средний Спирмен по лентам / группам, OOF);
 (2) сколько клик-информации в порядке ранкера внутри категории сверх нашего скора и сверх места (условная модель, как oracle_ranker.py):
     M1 f(z_s);  M1g + g(pos);  M1h + h(ранг в категории) + [одиночка];  M1gh — оба; оракул K' для M1h и M1gh (подбор на половине пользователей).
    python3.10 oracle_wcat.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:/avitoTech/tmp/fable")
sys.path.insert(0, r"D:/avitoTech/tmp")
import i_judge as J  # noqa: E402
import oracle_ranker as O  # noqa: E402

TR = Path(r"D:/avitoTech/competition/competition/train/impressions")
CACHE = Path(r"D:/avitoTech/tmp/oracle_cache")
NETS = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47", "nn_cv_imlp_s46", "nn_cv_imlp_s48"]
WEDGES = np.r_[0, 1, 2, 3, 4, 6, 10, 20, 100000]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def cats(base):
    p = CACHE / "cat.npy"
    if p.exists():
        return np.load(p)
    a, b, c = [], [], []
    for fn in base["files"]:
        t = pq.read_table(TR / str(fn), columns=["feed_id", "item_id", "category_id"])
        it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
        a.append(np.repeat(t.column("feed_id").to_numpy(), ln)); b.append(it.flatten().to_numpy())
        c.append(t.column("category_id").combine_chunks().flatten().to_numpy())
    keep, key = J.key_order(np.concatenate(a), np.concatenate(b))
    assert np.array_equal(key, base["key"])
    x = np.concatenate(c)[keep].astype(np.int32)
    np.save(str(p) + ".tmp.npy", x); import os; os.replace(str(p) + ".tmp.npy", p)
    return x


def mean_spearman(score, ref, grp, minsize=3):
    """средний по группам коэффициент Спирмена между score и ref (ref — чем меньше, тем выше)"""
    o = np.lexsort((score, grp)); rs = np.empty(len(o)); g_s = grp[o]
    st = np.r_[0, np.flatnonzero(g_s[1:] != g_s[:-1]) + 1]; ln = np.diff(np.r_[st, len(o)])
    rs[o] = np.arange(len(o)) - np.repeat(st, ln)
    o2 = np.lexsort((-ref, grp)); rr = np.empty(len(o2)); rr[o2] = np.arange(len(o2)) - np.repeat(st, ln)
    gi = np.repeat(np.arange(len(st)), ln); gi_full = np.empty(len(o), np.int64); gi_full[o] = gi
    n = ln[gi_full].astype(float); m = (n - 1) / 2
    num = np.bincount(gi_full, (rs - m) * (rr - m)); den = np.bincount(gi_full, (rs - m) ** 2)
    ok = ln >= minsize
    return np.mean(num[ok] / den[ok]), ok.sum()


def main():
    base = np.load(r"D:/avitoTech/tmp/fable/cache/i_base.npz")
    y = base["y"].astype(np.float64); pos = base["pos"].astype(np.int64); n = base["n"]; q = base["q"]; uid = base["uid"]
    F = len(n); start = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
    cat = cats(base).astype(np.int64)
    maxpos = np.zeros(F, np.int64); np.maximum.at(maxpos, gid, pos); fe = np.minimum(maxpos[gid] - pos, 6)
    EDGES = J.EDGES; NB = len(EDGES) - 1; pb = np.searchsorted(EDGES, pos, side="right") - 1
    m = (q > 0.9)[gid]; yy = y[m]; a = np.ones(NB); c = np.ones(7)
    for _ in range(60):
        a = np.bincount(pb[m], yy, NB) / np.bincount(pb[m], c[fe[m]], NB)
        c = np.bincount(fe[m], yy, 7) / np.bincount(fe[m], a[pb[m]], 7); c /= c[6]
    a = a / a[0]
    # группы (лента, категория), ранг внутри по pos
    gkey = gid.astype(np.int64) * 100000 + cat
    o = np.lexsort((pos, gkey)); gs = gkey[o]
    st = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]; ln = np.diff(np.r_[st, len(o)])
    wcr = np.empty(len(o), np.int64); wcr[o] = np.arange(len(o)) - np.repeat(st, ln)
    gsz = np.empty(len(o), np.int64); gsz[o] = np.repeat(ln, ln)
    grp = np.empty(len(o), np.int64); grp[o] = np.repeat(np.arange(len(st)), ln)
    wb = np.searchsorted(WEDGES, wcr, side="right") - 1
    wb = np.where(gsz == 1, len(WEDGES) - 1, wb)  # одиночки — свой уровень
    NW = len(WEDGES)
    rk = q < 0.5
    rkr = rk[gid]
    log(f"лент ранкера {rk.sum()}, групп (лента, категория) {len(st)}, средн. категорий в ленте {len(st) / F:.1f}, "
        f"доля строк-одиночек {np.mean(gsz == 1):.3f}")

    zs = J.feed_z(sum(J.feed_z(J.net_scores(x, base), gid, n) for x in NETS), gid, n)
    zp = J.feed_z(sum(J.feed_z(O.prod_scores(x, base), gid, n) for x in NETS), gid, n)
    # (1) воспроизведение порядка ранкера
    sel = np.flatnonzero(rkr)
    for nm, sc in (("голова ранкера", zp), ("основной скор", zs)):
        g1, k1 = mean_spearman(sc[sel], pos[sel].astype(float), gid[sel])
        g2, k2 = mean_spearman(sc[sel], pos[sel].astype(float), grp[sel])
        log(f"Спирмен с порядком ранкера — {nm}: по ленте {g1:.3f} ({k1} лент), внутри категории {g2:.3f} ({k2} групп ≥ 3)")
    # доля «между категориями» в порядке ранкера: Спирмен порядка ранкера с порядком по медиане pos своей категории
    med = np.zeros(len(st)); np.add.at(med, grp, pos); med = med / ln
    g3, _ = mean_spearman(-med[grp][sel], pos[sel].astype(float), gid[sel])
    log(f"Спирмен порядка ранкера с «только категория» (средний pos группы): {g3:.3f}")

    # (2) клик-информация внутри категории
    npos = np.bincount(gid, y, F); rkc = rk & (npos > 0)
    rows = np.flatnonzero(rkc[gid]); fmap = -np.ones(F, np.int64); fmap[np.flatnonzero(rkc)] = np.arange(rkc.sum()); g_r = fmap[gid[rows]]
    FR = rkc.sum(); off = np.log(a[pb[rows]]) + np.log(c[fe[rows]])
    T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
    t_y = T(y[rows]); t_off = T(off); t_g = T(g_r, torch.int64); t_np = T(npos[np.flatnonzero(rkc)])
    zr = T(zs[rows]); bs = torch.stack([zr, torch.relu(zr - 1), torch.relu(-zr - 1)], 1)
    t_pb = T(pb[rows], torch.int64); t_wb = T(wb[rows], torch.int64)
    u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
    half = (((u * 2654435761) % 1000003) % 2)[np.flatnonzero(rkc)]

    def fit(use_g, use_h, fmask=None):
        P = {"b": torch.zeros(3, dtype=torch.float64, requires_grad=True)}
        if use_g:
            P["g"] = torch.zeros(NB - 1, dtype=torch.float64, requires_grad=True)
        if use_h:
            P["h"] = torch.zeros(NW - 1, dtype=torch.float64, requires_grad=True)
        wf = torch.ones(FR, dtype=torch.float64) if fmask is None else T(fmask.astype(float)); wr = wf[t_g]

        def eta():
            e = (bs * P["b"]).sum(1)
            if use_g:
                e = e + torch.cat([torch.zeros(1, dtype=torch.float64), P["g"]])[t_pb]
            if use_h:
                e = e + torch.cat([torch.zeros(1, dtype=torch.float64), P["h"]])[t_wb]
            return e

        def nll():
            x = t_off + eta()
            mx = torch.full((FR,), -1e30, dtype=torch.float64).scatter_reduce(0, t_g, x.detach(), "amax")
            lse = mx + torch.log(torch.zeros(FR, dtype=torch.float64).index_add(0, t_g, torch.exp(x - mx[t_g])))
            return -((t_y * x * wr).sum() - (t_np * lse * wf).sum()) / (t_y * wr).sum()
        opt = torch.optim.LBFGS(list(P.values()), lr=1, max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20,
                                line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad(); L = nll(); L.backward(); return L
        opt.step(cl)
        with torch.no_grad():
            return nll().item(), {k: v.detach().numpy() for k, v in P.items()}, eta().numpy()

    res = {}
    for nm, g_, h_ in (("M1", 0, 0), ("M1g", 1, 0), ("M1h", 0, 1), ("M1gh", 1, 1)):
        L, P, _ = fit(g_, h_); res[nm] = (L, P)
        log(f"{nm:5s} nll/клик {L:.5f}" + (f"  h(ранг в кат.: 1,2,3,4-5,6-9,10-19,20+,одиночка) {np.round(P['h'], 2)}" if "h" in P else ""))
    log(f"нат: место сверх скора {res['M1'][0] - res['M1g'][0]:.4f}; ранг в категории сверх скора {res['M1'][0] - res['M1h'][0]:.4f}; "
        f"ранг в категории сверх скора и места {res['M1g'][0] - res['M1gh'][0]:.4f}")

    pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npp = np.bincount(pg, minlength=F)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npp], 1e-9)
    lbin = np.searchsorted(J.LB, n, side="right") - 1; h = np.histogram(base["test_ln"], J.LB)[0] / len(base["test_ln"])
    hs = np.bincount(lbin[rkc], minlength=len(J.LB) - 1) / rkc.sum(); af = (h / np.maximum(hs, 1e-9))[lbin] * rkc
    w = 1.0 / (a[pb[pidx]] * c[fe[pidx]]); den = np.bincount(pg, w, F) / np.maximum(npp, 1) * af
    _, clu = np.unique(u, return_inverse=True)

    def kq(score):
        return J.pos_disc(score, y.astype(np.int8), gid, start, pidx)
    sc = {k: np.full(len(y), -1e9) for k in ("M1", "M1g", "M1h", "M1gh")}
    for hh in (0, 1):
        fm = half == hh; loc = (half == 1 - hh)[g_r]; selr = rows[loc]
        for nm, g_, h_ in (("M1", 0, 0), ("M1g", 1, 0), ("M1h", 0, 1), ("M1gh", 1, 1)):
            _, _, e = fit(g_, h_, fm); sc[nm][selr] = e[loc]
    d0 = kq(sc["M1"])
    for nm in ("M1g", "M1h", "M1gh"):
        dd = np.bincount(pg, w * (kq(sc[nm]) - d0), F) / idcg * af
        est, se = J.clustered(dd, clu, clu.max() + 1, den.sum())
        log(f"оракул K' {nm} − M1: {est:+.5f} ± {se:.5f}")


if __name__ == "__main__":
    torch.set_num_threads(6)
    main()
