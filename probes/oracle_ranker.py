# -*- coding: utf-8 -*-
"""21.11 (H18): боевой ранкер как оракул — сколько информации о КЛИКАХ несёт настоящий порядок ранкера сверх нашего скора.

Ленты ранкера (q < 0.5) 32 OOF-файлов train, у ближних сетей это не виденные ленты. Модель клика внутри ленты (условный
мультиномиальный = Пуассон с эффектом ленты):  log E[y_i] = a_ленты + log a(pos_i) + log c(fe_i) + eta_i,
a(pos) — кривая просмотра, c(fe) — поправка «место от конца» (обрезка у последнего клика), обе по случайным лентам (q > 0.9),
как в i_judge.py. Варианты eta:
  M0  0                                  M0g  g0(pos)            — вся «клик-информация» порядка ранкера
  M1  f(z_s)  (скор сети, 3 базиса)       M1g  f(z_s) + g1(pos)   — остаток сверх нашего скора (оракул)
  M3  f(z_s) + d*z_prod (голова ранкера)  M3g  ... + g3(pos)
g(pos) — свободные уровни по корзинам pos (корзина pos 0 = 0). Ошибка кривой a(pos) входит в g0 и g1 одинаково -> смотреть и разность.
Оракул в NDCG: ранжирование по f(z_s) + g1(pos) (подбор на половине пользователей, оценка на другой) против z_s, судья K
(IPS 1/a(pos), длины test) и K' (IPS 1/(a*c)).
    python3.10 oracle_ranker.py [--nets a,b,...] [--seg]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:/avitoTech/tmp/fable")
import i_judge as J  # noqa: E402

R = Path(r"D:/avitoTech/competition/runs")
TR = Path(r"D:/avitoTech/competition/competition/train/impressions")
CACHE = Path(r"D:/avitoTech/tmp/oracle_cache")
EDGES = J.EDGES
NB = len(EDGES) - 1
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def prod_scores(net, base):
    p = CACHE / (net + "_prod.npy")
    if p.exists():
        return np.load(p)
    a, b, c = [], [], []
    for fn in base["files"]:
        t = pq.read_table(R / net / "oof_train" / str(fn), columns=["feed_id", "item_id", "prod"])
        a.append(t.column("feed_id").to_numpy()); b.append(t.column("item_id").to_numpy()); c.append(t.column("prod").to_numpy())
    keep, key = J.key_order(np.concatenate(a), np.concatenate(b))
    assert np.array_equal(key, base["key"]), net
    s = np.concatenate(c)[keep].astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(str(p) + ".tmp.npy", s); os.replace(str(p) + ".tmp.npy", p)
    return s


def feed_side(base):
    """по ленте: длина истории, категория не нужна; ключ ленты -> строка base"""
    p = CACHE / "feedside.npz"
    if p.exists():
        return np.load(p)
    fids, hl = [], []
    for fn in base["files"]:
        t = pq.read_table(TR / str(fn), columns=["feed_id", "history__item_id"])
        fids.append(t.column("feed_id").to_numpy())
        hl.append(np.diff(t.column("history__item_id").combine_chunks().offsets.to_numpy()))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(str(p) + ".tmp.npz", feed_id=np.concatenate(fids), hlen=np.concatenate(hl)); os.replace(str(p) + ".tmp.npz", p)
    return np.load(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="nn_pair12_imlp_s45,nn_pair12_imlp_s47,nn_cv_imlp_s46,nn_cv_imlp_s48")
    ap.add_argument("--seg", action="store_true")
    ap.add_argument("--rich", action="store_true", help="только оракул: g(pos) отдельно по третям скора + оценка K''")
    args = ap.parse_args()
    nets = args.nets.split(",")
    base = np.load(r"D:/avitoTech/tmp/fable/cache/i_base.npz")
    y = base["y"].astype(np.float64); pos = base["pos"].astype(np.int64); n = base["n"]; q = base["q"]; uid = base["uid"]; ts = base["ts"]
    F = len(n); start = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
    feed_of = (base["key"] >> 32).astype(np.int64)
    maxpos = np.zeros(F, np.int64); np.maximum.at(maxpos, gid, pos)
    fe = np.minimum(maxpos[gid] - pos, 6)
    pb = np.searchsorted(EDGES, pos, side="right") - 1
    npos = np.bincount(gid, y, F)
    day = (ts + 3 * 3600) // 86400 - 20702

    # ---- кривая просмотра a(pb) и поправка c(fe) по случайным лентам (как i_judge.build_base)
    m = (q > 0.9)[gid]
    yy = y[m]; a = np.ones(NB); c = np.ones(7)
    for _ in range(60):
        a = np.bincount(pb[m], yy, NB) / np.bincount(pb[m], c[fe[m]], NB)
        c = np.bincount(fe[m], yy, 7) / np.bincount(fe[m], a[pb[m]], 7); c /= c[6]
    a = a / a[0]
    log("кривая просмотра log a:", " ".join(f"{EDGES[i]}:{np.log(a[i]):+.2f}" for i in range(NB)))
    log("поправка от конца log c(0..6):", " ".join(f"{np.log(x):+.2f}" for x in c))

    # ---- скоры
    zs = sum(J.feed_z(J.net_scores(x, base), gid, n) for x in nets); zs = J.feed_z(zs, gid, n)
    zp = sum(J.feed_z(prod_scores(x, base), gid, n) for x in nets); zp = J.feed_z(zp, gid, n)
    log("скоры:", "+".join(nets))

    # ---- ленты ранкера с кликами
    rk = (q < 0.5) & (npos > 0)
    rows = np.flatnonzero(rk[gid])
    fmap = -np.ones(F, np.int64); fmap[np.flatnonzero(rk)] = np.arange(rk.sum())
    g_r = fmap[gid[rows]]; FR = rk.sum()
    off = np.log(a[pb[rows]]) + np.log(c[fe[rows]])
    u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
    half = (((u * 2654435761) % 1000003) % 2)[np.flatnonzero(rk)]  # половина пользователей
    log(f"лент ранкера с кликами {FR}, строк {len(rows)}, кликов {int(y[rows].sum())}")

    T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
    t_y = T(y[rows]); t_off = T(off); t_g = T(g_r, torch.int64); t_pb = T(pb[rows], torch.int64)
    t_zs = T(zs[rows]); t_zp = T(zp[rows])
    t_npos = T(npos[np.flatnonzero(rk)])
    basis_s = torch.stack([t_zs, torch.relu(t_zs - 1), torch.relu(-t_zs - 1)], 1)

    def fit(use_s, use_p, use_g, fmask=None, segs=None, nseg=1):
        """условный мультиномиальный; fmask — подмножество лент (bool по FR); segs — номер сегмента строки (для beta, g по сегментам)"""
        k = nseg
        P = {}
        if use_s:
            P["b"] = torch.zeros(k, 3, dtype=torch.float64, requires_grad=True)
        if use_p:
            P["d"] = torch.zeros(k, dtype=torch.float64, requires_grad=True)
        if use_g:
            P["g"] = torch.zeros(k, NB - 1, dtype=torch.float64, requires_grad=True)
        sg = torch.zeros(len(rows), dtype=torch.int64) if segs is None else T(segs, torch.int64)
        w_f = torch.ones(FR, dtype=torch.float64) if fmask is None else T(fmask.astype(np.float64))
        w_r = w_f[t_g]

        def eta():
            e = torch.zeros(len(rows), dtype=torch.float64)
            if use_s:
                e = e + (basis_s * P["b"][sg]).sum(1)
            if use_p:
                e = e + P["d"][sg] * t_zp
            if use_g:
                gg = torch.cat([torch.zeros(k, 1, dtype=torch.float64), P["g"]], 1)
                e = e + gg[sg, t_pb]
            return e

        def nll():
            x = t_off + eta()
            mx = torch.full((FR,), -1e30, dtype=torch.float64).scatter_reduce(0, t_g, x.detach(), "amax")
            se = torch.zeros(FR, dtype=torch.float64).index_add(0, t_g, torch.exp(x - mx[t_g]))
            lse = mx + torch.log(se)
            return -((t_y * x * w_r).sum() - (t_npos * lse * w_f).sum()) / (t_y * w_r).sum()

        if not P:
            with torch.no_grad():
                return nll().item(), {}, eta().numpy()
        opt = torch.optim.LBFGS(list(P.values()), lr=1, max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); L = nll(); L.backward(); return L
        opt.step(closure)
        with torch.no_grad():
            return nll().item(), {kk: v.detach().numpy().copy() for kk, v in P.items()}, eta().numpy()

    res = {}
    for nm, s_, p_, g_ in () if args.rich else (("M0", 0, 0, 0), ("M0g", 0, 0, 1), ("M1", 1, 0, 0), ("M1g", 1, 0, 1), ("M3", 1, 1, 0), ("M3g", 1, 1, 1)):
        L, P, _ = fit(s_, p_, g_)
        res[nm] = (L, P)
        log(f"{nm:4s} nll/клик {L:.5f}" + (f"  beta {np.round(P['b'][0], 3)}" if "b" in P else "") + (f"  d {P['d'][0]:.3f}" if "d" in P else ""))
    if not args.rich:
        L0 = res["M0"][0]
        log("--- нат на клик (меньше nll = лучше):")
        log(f"  весь порядок ранкера (M0 -> M0g): {L0 - res['M0g'][0]:.4f}")
        log(f"  наш скор (M0 -> M1):              {L0 - res['M1'][0]:.4f}")
        log(f"  остаток ранкера сверх скора (M1 -> M1g): {res['M1'][0] - res['M1g'][0]:.4f}")
        log(f"  голова ранкера сверх скора (M1 -> M3):   {res['M1'][0] - res['M3'][0]:.4f};  остаток сверх скора+головы (M3 -> M3g): {res['M3'][0] - res['M3g'][0]:.4f}")
        gz = lambda P: np.r_[0.0, P["g"][0]]
        log("  g(pos) по корзинам (pos: весь / сверх скора / сверх скора+головы):")
        for i in range(NB):
            log(f"    pos {EDGES[i]:>4d}+  {gz(res['M0g'][1])[i]:+.3f}  {gz(res['M1g'][1])[i]:+.3f}  {gz(res['M3g'][1])[i]:+.3f}"
                f"   (строк {np.sum(pb[rows] == i)}, кликов {int(y[rows][pb[rows] == i].sum())})")

    # ---- оракул в NDCG: подбор на половине пользователей, оценка на другой
    pidx_all = np.flatnonzero(y > 0); pg_all = gid[pidx_all]
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[np.bincount(pg_all, minlength=F)], 1e-9)
    LB = J.LB; lbin = np.searchsorted(LB, n, side="right") - 1
    h = np.histogram(base["test_ln"], LB)[0] / len(base["test_ln"])

    def kjudge(score, mask_f, wpos):
        d = J.pos_disc(score, y.astype(np.int8), gid, start, pidx_all)
        hs = np.bincount(lbin[mask_f], minlength=len(LB) - 1) / max(mask_f.sum(), 1)
        af = (h / np.maximum(hs, 1e-9))[lbin] * mask_f
        num = np.bincount(pg_all, wpos * d, F) / idcg * af
        den = np.bincount(pg_all, wpos, F) / np.maximum(np.bincount(pg_all, minlength=F), 1) * af
        return num.sum() / den.sum(), num, den

    wa = 1.0 / a[pb[pidx_all]]; wac = 1.0 / (a[pb[pidx_all]] * c[fe[pidx_all]])
    wfar = wa * (fe[pidx_all] >= 3)
    terc = np.digitize(zs[rows], np.quantile(zs[rows], [1 / 3, 2 / 3]))
    variants = (("скор", 0, None), ("скор+голова", 1, None)) if not args.rich else (("скор", 0, None), ("скор, g по третям скора", 0, terc))
    for tag, use_p, sgs in variants:
        sc_base = np.full(len(y), -1e9); sc_or = np.full(len(y), -1e9); sc_sp = np.full(len(y), -1e9)
        for hh in (0, 1):
            fm = half == hh
            _, P1, e1 = fit(1, use_p, 0, fmask=fm)
            _, P2, e2 = fit(1, use_p, 1, fmask=fm, segs=sgs, nseg=1 if sgs is None else 3)
            sel = rows[(half == 1 - hh)[g_r]]
            loc = (half == 1 - hh)[g_r]
            sc_base[sel] = e1[loc]; sc_or[sel] = e2[loc]
        rkf = rk.copy()
        for wn, wv in (("K (1/a)", wa), ("K' (1/(a*c))", wac), ("K'' (1/a, fe>=3)", wfar)):
            b0, nb_, db = kjudge(sc_base, rkf, wv); o0, no_, do_ = kjudge(sc_or, rkf, wv)
            z0, _, _ = kjudge(np.where(rk[gid], zs, -1e9), rkf, wv)
            dd = no_ - nb_
            _, cl = np.unique(u, return_inverse=True)
            _, se = J.clustered(dd - (o0 - b0) * db, cl, cl.max() + 1, db.sum())
            log(f"NDCG {wn:13s} [{tag}]: z_s {z0:.5f}, f(скор{'+голова' if use_p else ''}) {b0:.5f}, + оракул g(pos) {o0:.5f}  "
                f"(оракул {o0 - b0:+.5f} ± {se:.5f})")

    if args.seg:
        segment_report(fit, rows, g_r, rk, gid, base, day, n, uid, FR, y, pb, log)


def segment_report(fit, rows, g_r, rk, gid, base, day, n, uid, FR, y, pb, log_):
    fs = feed_side(base)
    fk = (base["key"] >> 32).astype(np.int64)
    start = np.r_[0, np.cumsum(n)[:-1]]
    ff = fk[start]
    o = np.argsort(fs["feed_id"]); hl = fs["hlen"][o][np.searchsorted(fs["feed_id"][o], ff)]
    rkf = np.flatnonzero(rk)
    defs = {
        "длина истории": (np.digitize(hl[rkf], [17, 129, 256]), ["<=16", "17-128", "129-255", "256"]),
        "аноним": ((uid[rkf] == 0).astype(int), ["известный", "аноним"]),
        "дни": (np.digitize(day[rkf], [5, 11]), ["0-4", "5-8", "11-13"]),
        "длина ленты": (np.digitize(n[rkf], [30, 85]), ["<30", "30-84", "85+"]),
    }
    for nm, (sf, labels) in defs.items():
        k = len(labels)
        segs = sf[g_r]
        L1, P1, _ = fit(1, 0, 0, segs=segs, nseg=k)
        L2, P2, _ = fit(1, 0, 1, segs=segs, nseg=k)
        log_(f"сегменты «{nm}»: остаток сверх скора {L1 - L2:.4f} нат/клик в целом")
        for j in range(k):
            fm = sf == j
            Ls1, _, _ = fit(1, 0, 0, fmask=fm); Ls2, Pg, _ = fit(1, 0, 1, fmask=fm)
            g = np.r_[0.0, Pg["g"][0]]
            log_(f"    {labels[j]:10s} лент {fm.sum():6d}: остаток {Ls1 - Ls2:.4f} нат/клик; g(pos 4-5) {g[5]:+.2f}, g(pos 11-14) {g[8]:+.2f}, "
                 f"g(pos 36-47) {g[11]:+.2f}; beta_s {P1['b'][j][0]:.3f}")


if __name__ == "__main__":
    torch.set_num_threads(6)
    main()
