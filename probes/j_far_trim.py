# -*- coding: utf-8 -*-
"""21.11 (по отчёту красной команды, agents/REPORT_2111_redteam_oracle.md): согласованный судья для ДАЛЬНИХ сетей на val3 (ленты train дней 11–13).

K-far (j_far.py) — IPS 1/a, концевые клики полным весом — почти слеп к изменениям, сдвигающим модель к «верху ранкера» (голова, --aux-wcat, отключение
головы): правило оракула по K −0.0002, по согласованным судьям +0.005. Здесь:
  Kt  — ленты ранкера (q < 0.5) с выброшенным хвостом fe < 7 (fe = место от конца ленты по pos; строки хвоста убираются целиком), IPS 1/a_t(pos),
        a_t — кривая просмотра по случайным лентам OOF (q > 0.9) на строках fe >= 7, длины test (по обрезанным длинам), кластер по пользователю;
  K   — обычный K-far (для сравнения);  R — случайные ленты (q > 0.9), обычный NDCG;
  близость к ранкеру — средний Спирмен скора с −pos внутри ленты ранкера (A и B).
    python3.10 j_far_trim.py A1,A2 B1,B2 [--v D:/avitoTech/val3] [--pred val2_pred_v3.parquet] [--trim 7]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RUNS = Path(r"D:/avitoTech/competition/runs"); C = Path(r"D:/avitoTech/tmp/fable/cache")
EDGES = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
LB = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]
NB = len(EDGES) - 1
ap = argparse.ArgumentParser()
ap.add_argument("A"); ap.add_argument("B")
ap.add_argument("--v", default=r"D:/avitoTech/val3"); ap.add_argument("--pred", default="val2_pred_v3.parquet")
ap.add_argument("--trim", type=int, default=7)
a = ap.parse_args()
A = a.A.split(","); B = a.B.split(",")

# кривая просмотра на строках fe >= trim по случайным лентам OOF
b = np.load(C / "i_base.npz"); test_ln = b["test_ln"]
by = b["y"].astype(float); bpos = b["pos"].astype(np.int64); bn = b["n"]; bq = b["q"]
bg = np.repeat(np.arange(len(bn)), bn); bmax = np.zeros(len(bn), np.int64); np.maximum.at(bmax, bg, bpos); bfe = bmax[bg] - bpos
mr = (bq > 0.9)[bg] & (bfe >= a.trim); bpb = np.searchsorted(EDGES, bpos, side="right") - 1
at = np.bincount(bpb[mr], by[mr], NB) / np.maximum(np.bincount(bpb[mr], minlength=NB), 1); at = at / at[0]
at_all = np.bincount(bpb[(bq > 0.9)[bg]], by[(bq > 0.9)[bg]], NB) / np.maximum(np.bincount(bpb[(bq > 0.9)[bg]], minlength=NB), 1); at_all /= at_all[0]
e = b["e"]

m = np.load(Path(a.v) / "meta.npz")
fid, iid, pos = [], [], []
for f in sorted(glob.glob(str(Path(a.v) / "train" / "impressions" / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos"]); it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    fid.append(np.repeat(t.column("feed_id").to_numpy(), ln)); iid.append(it.flatten().to_numpy()); pos.append(t.column("pos").combine_chunks().flatten().to_numpy())
key = np.concatenate(fid).astype(np.int64) * (1 << 32) + np.concatenate(iid); pos = np.concatenate(pos); ok = np.argsort(key); ks = key[ok]

t0 = pq.read_table(RUNS / A[0] / a.pred).to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o]
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
ix = np.searchsorted(ks, k0[o]); assert np.array_equal(ks[ix], k0[o]); pr = pos[ok][ix].astype(np.int64)
mx = np.zeros(F, np.int64); np.maximum.at(mx, g, pr); fe = mx[g] - pr
om = np.argsort(m["feed_id"]); j = om[np.searchsorted(m["feed_id"][om], f[st])]; assert (m["feed_id"][j] == f[st]).all()
q = m["q"][j]; u = m["user_id"][j].astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
_, cl = np.unique(u, return_inverse=True); ncl = cl.max() + 1
h = np.histogram(test_ln, LB)[0] / len(test_ln)


def zsum(runs):
    s = 0.0
    for r in runs:
        t = pq.read_table(RUNS / r / a.pred).to_pandas()
        if not np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0):
            raise SystemExit("порядок строк не совпал: " + r)
        x = t.score.values[o].astype(np.float64); mu = np.bincount(g, x) / n; v = np.bincount(g, (x - mu[g]) ** 2) / n
        s = s + (x - mu[g]) / (np.sqrt(v[g]) + 1e-9)
    return s


def judge(keep, sA, sB, wfun, relen):
    """keep — строки, которые остаются в лентах; NDCG по оставшимся строкам; wfun(pos позитива) — вес IPS"""
    rows = np.flatnonzero(keep); gg = g[rows]; yy = y[rows]
    fm = np.zeros(F, bool); fm[np.unique(gg)] = True
    nn = np.bincount(gg, minlength=F); stt = np.r_[0, np.cumsum(nn)[:-1]]
    pidx = np.flatnonzero(yy > 0); pg = gg[pidx]; npos = np.bincount(pg, minlength=F)
    fm &= npos > 0
    if fm.sum() == 0:
        return None
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(max(nn.max(), 1) + 1) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)

    def disc(s):
        sc = s[rows]; od = np.lexsort((yy, -sc, gg)); r_ = np.empty(len(od), np.int64); r_[od] = np.arange(len(od)) - stt[gg[od]]
        return 1.0 / np.log2(r_[pidx] + 2.0)
    dA, dB = disc(sA), disc(sB); w = wfun(pr[rows][pidx])
    af = fm.astype(float)
    if relen:
        lb = np.searchsorted(LB, nn, side="right") - 1; hs = np.bincount(lb[fm], minlength=len(LB) - 1) / fm.sum(); af = (h / np.maximum(hs, 1e-9))[lb] * fm
    num = np.bincount(pg, w * (dA - dB), F) / idcg * af; den = np.bincount(pg, w, F) / np.maximum(npos, 1) * af
    lvl = (np.bincount(pg, w * dB, F) / idcg * af).sum() / den.sum()
    x = num.sum() / den.sum(); r = np.bincount(cl, num - x * den, ncl)
    return x, np.sqrt(max((r ** 2).sum() - r.sum() ** 2 / ncl, 0.0)) / den.sum(), lvl, int(fm.sum())


def spearman_rank(s, mask_rows):
    rows = np.flatnonzero(mask_rows); gg = g[rows]
    o1 = np.lexsort((s[rows], gg)); o2 = np.lexsort((-pr[rows], gg))
    nn = np.bincount(gg, minlength=F); stt = np.r_[0, np.cumsum(nn)[:-1]]
    r1 = np.empty(len(rows)); r1[o1] = np.arange(len(rows)) - stt[gg[o1]]
    r2 = np.empty(len(rows)); r2[o2] = np.arange(len(rows)) - stt[gg[o2]]
    mm = (nn[gg] - 1) / 2; num = np.bincount(gg, (r1 - mm) * (r2 - mm), F); den = np.bincount(gg, (r1 - mm) ** 2, F)
    okf = nn >= 3
    return np.mean(num[okf] / den[okf])


sA, sB = zsum(A), zsum(B)
rk = (q < 0.5)[g]
print("A =", "+".join(A), "\nB =", "+".join(B), f"\nлент {F}; {a.v}, {a.pred}; обрезка fe >= {a.trim}")
print("log a_t (fe>=trim):", " ".join(f"{np.log(max(x, 1e-9)):+.2f}" for x in at))
for nm, keep, wf, rl in (
        (f"Kt (ранкер, хвост fe<{a.trim} убран, IPS 1/a_t, длины test)", rk & (fe >= a.trim), lambda pp: 1.0 / at[np.searchsorted(EDGES, pp, side='right') - 1], True),
        ("K  (обычный K-far: все строки, IPS 1/e)", rk, lambda pp: 1.0 / e[np.searchsorted(EDGES, pp, side='right') - 1], True),
        ("R  (случайные q>0.9, обычный NDCG)", (q > 0.9)[g], lambda pp: np.ones(len(pp)), False)):
    res = judge(keep, sA, sB, wf, rl)
    if res is None:
        print(f"{nm}: лент нет"); continue
    x, se, lvl, nf = res
    print(f"{nm}: A − B = {x:+.5f} ± {se:.5f} ({x / se:+.1f}σ)   уровень B {lvl:.4f}, лент {nf}")
print(f"близость к порядку ранкера (средний Спирмен скора с −pos в лентах ранкера): A {spearman_rank(sA, rk):+.4f}, B {spearman_rank(sB, rk):+.4f}")
