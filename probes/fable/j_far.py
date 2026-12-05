# -*- coding: utf-8 -*-
"""j_far (Fable J, 16.11): судья для ДАЛЬНИХ сетей (--day-max 8) на отложенных лентах train дней 11–13 — «K-far».

    python3.10 j_far.py A1,A2 B1,B2 [--v D:/avitoTech/val3] [--pred val2_pred_v3.parquet] [--gamma 1.0]

Набор из нескольких сетей = бленд (среднее z-score в ленте). Ленты берутся из <v>/train/impressions (pos) и <v>/meta.npz (q, user_id, day),
предсказания — runs/<имя>/<pred> (eval_val2.py --v2 <v> --tag v3). Печатает:
  K-far — ленты ранкера (q < 0.5): NDCG с поправкой на просмотр 1/e(pos) (кривая из cache/i_base.npz), перевзвешено под длины test, кластер по пользователю;
  R     — случайные ленты (q > 0.9), обычный NDCG;
  M     — все ленты, поправка в степени (1 − q), без перевзвешивания длин (как i7_d256.py).
Расстояние для дальних сетей — 3–5 дней (istat A+B, covis P2). Для val2 (q >= 0.5) K-far пуст, остаются R и M.
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq

RUNS = Path(r"D:/avitoTech/competition/runs"); C = Path(r"D:/avitoTech/tmp/fable/cache")
EDGES = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
LB = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]
ap = argparse.ArgumentParser()
ap.add_argument("A"); ap.add_argument("B")
ap.add_argument("--v", default=r"D:/avitoTech/val3"); ap.add_argument("--pred", default="val2_pred_v3.parquet")
ap.add_argument("--gamma", type=float, default=1.0)
a = ap.parse_args()
A = a.A.split(","); B = a.B.split(",")
b = np.load(C / "i_base.npz"); e = b["e"]; test_ln = b["test_ln"]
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
p = np.flatnonzero(y > 0); pg = g[p]; npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max() + 1) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)

def disc(runs):
    s = 0.0
    for r in runs:
        t = pq.read_table(RUNS / r / a.pred).to_pandas()
        if not np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0):
            raise SystemExit("порядок строк не совпал: " + r)
        x = t.score.values[o].astype(np.float64); mu = np.bincount(g, x) / n; v = np.bincount(g, (x - mu[g]) ** 2) / n
        s = s + (x - mu[g]) / (np.sqrt(v[g]) + 1e-9)
    od = np.lexsort((y, -s, g)); r_ = np.empty(len(od), np.int64); r_[od] = np.arange(len(od)) - st[g[od]]
    return 1.0 / np.log2(r_[p] + 2.0)

dA = disc(A); dB = disc(B); dd = dA - dB
om = np.argsort(m["feed_id"]); j = om[np.searchsorted(m["feed_id"][om], f[st])]; assert (m["feed_id"][j] == f[st]).all()
q = m["q"][j]; day = m["day"][j]; u = m["user_id"][j].astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
_, cl = np.unique(u, return_inverse=True); ncl = cl.max() + 1
ix = np.searchsorted(ks, k0[o][p]); assert np.array_equal(ks[ix], k0[o][p]); pp = pos[ok][ix].astype(int)
ee = e[np.searchsorted(EDGES, pp, side="right") - 1]
lbin = np.searchsorted(LB, n, side="right") - 1; h = np.histogram(test_ln, LB)[0] / len(test_ln)

def est(mask, w, relen):
    if mask.sum() == 0:
        return None
    af = mask.astype(float)
    if relen:
        hs = np.bincount(lbin[mask], minlength=len(LB) - 1) / mask.sum(); af = (h / np.maximum(hs, 1e-9))[lbin] * mask
    num = np.bincount(pg, w * dd, F) / idcg * af; den = np.bincount(pg, w, F) / np.maximum(npos, 1) * af
    lvl = (np.bincount(pg, w * dB, F) / idcg * af).sum() / den.sum()
    x = num.sum() / den.sum(); r = np.bincount(cl, num - x * den, ncl)
    return x, np.sqrt(max((r ** 2).sum() - r.sum() ** 2 / ncl, 0.0)) / den.sum(), lvl, int(mask.sum())

def show(name, t):
    if t is None:
        print(f"{name}: лент нет"); return
    print(f"{name}: A − B = {t[0]:+.5f} ± {t[1]:.5f} ({t[0] / t[1]:+.1f}σ)   уровень B {t[2]:.4f}, лент {t[3]}")

print("A =", "+".join(A), "\nB =", "+".join(B), f"\nлент {F}, позитивов {len(p)}; {a.v}, {a.pred}")
wk = 1.0 / ee ** a.gamma; one = np.ones(len(p))
rk = q < 0.5
show("K-far (ранкер q<0.5, поправка на просмотр, длины test)", est(rk, wk, True))
for d in np.unique(day):
    if (rk & (day == d)).sum() > 1000:
        show(f"   день {d}", est(rk & (day == d), wk, True))
for lo, hi in ((0, 30), (30, 85), (85, 100000)):
    if (rk & (n >= lo) & (n < hi)).sum() > 1000:
        show(f"   длина {lo}–{hi if hi < 99999 else '…'}", est(rk & (n >= lo) & (n < hi), wk, True))
show("R (случайные q>0.9, обычный NDCG)", est(q > 0.9, one, False))
show("M (все ленты, поправка^(1−q))", est(np.ones(F, bool), 1.0 / ee ** (a.gamma * (1 - q[pg])), False))
