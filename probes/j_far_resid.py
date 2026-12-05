# -*- coding: utf-8 -*-
"""22.11: сколько знания ранкера уже забрала сеть — остаток порядка ранкера сверх скора дальней сети на val3 (ленты ранкера дней 11–13).

Условная мультиномиальная модель клика внутри ленты ранкера (q < 0.5, хвост fe < trim убран, как в Kt j_far_trim.py):
  M0   eta = log a_t(pos)                       — только кривая просмотра
  M0g  eta = g(pos)                             — весь порядок ранкера (свободные уровни по корзинам pos)
  M1   eta = log a_t(pos) + f(z_s)              — наш скор (3 базиса)
  M1g  eta = g(pos) + f(z_s)                    — остаток ранкера сверх нашего скора
Нат на клик: скор (M0 -> M1), весь ранкер (M0 -> M0g), остаток (M1 -> M1g). Разность остатков между сетями = сколько знания ранкера
забрала голова. Ошибка кривой a_t одинакова у всех сетей (входит в M0 -> M0g и остатки), разности её не содержат.
    python3.10 j_far_resid.py far_nohead far_shufhead far_imlp far_wcat ...   (каждый аргумент — сеть или бленд a,b)
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

RUNS = Path(r"D:/avitoTech/competition/runs"); C = Path(r"D:/avitoTech/tmp/fable/cache")
EDGES = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
NB = len(EDGES) - 1
ap = argparse.ArgumentParser()
ap.add_argument("nets", nargs="+")
ap.add_argument("--v", default=r"D:/avitoTech/val3"); ap.add_argument("--pred", default="val2_pred_v3.parquet")
ap.add_argument("--trim", type=int, default=7)
a = ap.parse_args()

b = np.load(C / "i_base.npz")
by = b["y"].astype(float); bpos = b["pos"].astype(np.int64); bn = b["n"]; bq = b["q"]
bg = np.repeat(np.arange(len(bn)), bn); bmax = np.zeros(len(bn), np.int64); np.maximum.at(bmax, bg, bpos); bfe = bmax[bg] - bpos
mr = (bq > 0.9)[bg] & (bfe >= a.trim); bpb = np.searchsorted(EDGES, bpos, side="right") - 1
at = np.bincount(bpb[mr], by[mr], NB) / np.maximum(np.bincount(bpb[mr], minlength=NB), 1); at = at / at[0]

m = np.load(Path(a.v) / "meta.npz")
fid, iid, pos = [], [], []
for f in sorted(glob.glob(str(Path(a.v) / "train" / "impressions" / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos"]); it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    fid.append(np.repeat(t.column("feed_id").to_numpy(), ln)); iid.append(it.flatten().to_numpy()); pos.append(t.column("pos").combine_chunks().flatten().to_numpy())
key = np.concatenate(fid).astype(np.int64) * (1 << 32) + np.concatenate(iid); pos = np.concatenate(pos); ok = np.argsort(key); ks = key[ok]

first = a.nets[0].split(",")[0]
t0 = pq.read_table(RUNS / first / a.pred).to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o].astype(np.float64)
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
ix = np.searchsorted(ks, k0[o]); assert np.array_equal(ks[ix], k0[o]); pr = pos[ok][ix].astype(np.int64)
mx = np.zeros(F, np.int64); np.maximum.at(mx, g, pr); fe = mx[g] - pr
om = np.argsort(m["feed_id"]); j = om[np.searchsorted(m["feed_id"][om], f[st])]; assert (m["feed_id"][j] == f[st]).all()
q = m["q"][j]

keep = (q < 0.5)[g] & (fe >= a.trim)
npos_k = np.bincount(g[keep], y[keep], F)
okf = (q < 0.5) & (npos_k > 0)
rows = np.flatnonzero(keep & okf[g])
fmap = -np.ones(F, np.int64); fmap[np.flatnonzero(okf)] = np.arange(okf.sum()); gr = fmap[g[rows]]; FR = int(okf.sum())
pb = np.searchsorted(EDGES, pr[rows], side="right") - 1
print(f"val3: лент ранкера с кликом после обрезки fe >= {a.trim}: {FR}, строк {len(rows)}, кликов {int(y[rows].sum())}")

T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
t_y = T(y[rows]); t_g = T(gr, torch.int64); t_pb = T(pb, torch.int64); t_off = T(np.log(np.maximum(at[pb], 1e-9)))
t_np = T(np.bincount(gr, y[rows], FR))


def zsum(runs):
    s = 0.0
    for r in runs:
        t = pq.read_table(RUNS / r / a.pred).to_pandas()
        if not np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0):
            raise SystemExit("порядок строк не совпал: " + r)
        x = t.score.values[o].astype(np.float64); mu = np.bincount(g, x) / n; v = np.bincount(g, (x - mu[g]) ** 2) / n
        s = s + (x - mu[g]) / (np.sqrt(v[g]) + 1e-9)
    s = s[rows]
    gg = gr; nn = np.bincount(gg, minlength=FR); mu = np.bincount(gg, s, FR) / nn; v = np.bincount(gg, (s - mu[gg]) ** 2, FR) / nn
    return (s - mu[gg]) / (np.sqrt(v[gg]) + 1e-9)


def fit(zs, use_s, use_g):
    P = {}
    if use_s:
        P["b"] = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    if use_g:
        P["g"] = torch.zeros(NB - 1, dtype=torch.float64, requires_grad=True)
    basis = None if zs is None else torch.stack([T(zs), torch.relu(T(zs) - 1), torch.relu(-T(zs) - 1)], 1)

    def nll():
        x = torch.zeros(len(rows), dtype=torch.float64)
        x = x + (torch.cat([torch.zeros(1, dtype=torch.float64), P["g"]])[t_pb] if use_g else t_off)
        if use_s:
            x = x + (basis * P["b"]).sum(1)
        mxx = torch.full((FR,), -1e30, dtype=torch.float64).scatter_reduce(0, t_g, x.detach(), "amax")
        lse = mxx + torch.log(torch.zeros(FR, dtype=torch.float64).index_add(0, t_g, torch.exp(x - mxx[t_g])))
        return -((t_y * x).sum() - (t_np * lse).sum()) / t_y.sum()

    if not P:
        with torch.no_grad():
            return nll().item()
    opt = torch.optim.LBFGS(list(P.values()), lr=1, max_iter=200, tolerance_grad=1e-10, tolerance_change=1e-13, history_size=20,
                            line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad(); L = nll(); L.backward(); return L
    opt.step(cl)
    with torch.no_grad():
        return nll().item()


L0 = fit(None, 0, 0); L0g = fit(None, 0, 1)
print(f"весь порядок ранкера (M0 -> M0g): {L0 - L0g:.5f} нат/клик")
print(f"{'сеть':38s} {'скор M0->M1':>12s} {'остаток M1->M1g':>16s} {'доля остатка':>13s}")
for spec in a.nets:
    zs = zsum(spec.split(","))
    L1 = fit(zs, 1, 0); L1g = fit(zs, 1, 1)
    print(f"{spec:38s} {L0 - L1:12.5f} {L1 - L1g:16.5f} {(L1 - L1g) / max(L0 - L0g, 1e-9):13.3f}", flush=True)
