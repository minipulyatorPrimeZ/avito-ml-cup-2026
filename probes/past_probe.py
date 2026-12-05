"""Сигнал прошлых показов (25_past.py) по давности: train (64 файла, ленты ранкера и случайные q>0.9) против val (окна 2 и 3).
Мера для признака: средний z-score (внутри ленты) у позитивов в лентах с прошлым; 0 = нет сигнала.
Вопрос: держится ли сигнал при давности 8–20 дней (как у test), если в train прошлое в основном свежее (медиана 3 дня)."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
PD = Path(r"D:\avitoTech\feats\past_nn")
NAMES = ["has", "lgap", "n_exp", "n_clk", "sk_max", "sk_top3", "sk_n90", "cl_max", "cat_exp", "cat_clk", "same_shown", "same_clk"]
FE = [4, 5, 6, 7, 8, 9, 10]
z = np.load(r"D:\avitoTech\feats\rnd.npz")
rq_fid, rq_q = z["feed_id"], z["q"]


def zmean(x, y, off):
    """средний z-score признака x у позитивов (z внутри ленты); off — границы лент"""
    out = []
    for a, b in zip(off[:-1], off[1:]):
        yy = y[a:b]
        if yy.sum() == 0 or b - a < 3:
            continue
        xx = x[a:b].astype(np.float64)
        sd = xx.std()
        if sd < 1e-6:
            out.append(0.0)
            continue
        out.append(((xx - xx.mean()) / sd)[yy > 0].mean())
    return np.array(out)


def collect(split, f, key):
    t = pq.read_table(f, columns=["feed_id", "target"])
    a = t.column("target").combine_chunks()
    off, y = a.offsets.to_numpy(), a.values.to_numpy()
    zz = np.load(PD / split / (f.name + ".npz"))
    X = np.zeros((len(y), 12), np.float32)
    X[zz["idx" + key]] = zz["x" + key]
    hasf = X[off[:-1].clip(max=len(y) - 1), 0] > 0
    return t.column("feed_id").to_numpy(), off, y, X, hasf


def report(name, rows):
    """rows: list of (gap_days, {feat: zmean})"""
    g = np.array([r[0] for r in rows])
    print(f"\n== {name}: лент с прошлым и кликом {len(rows):,}")
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 5), (5, 9), (9, 14), (14, 40)):
        m = (g >= lo) & (g < hi)
        if m.sum() < 150:
            continue
        s = []
        for j in FE:
            v = np.array([rows[i][1][j] for i in np.flatnonzero(m)])
            s.append(f"{NAMES[j]} {v.mean():+.3f}±{v.std() / np.sqrt(len(v)):.3f}")
        print(f"  давность [{lo},{hi}) дн., лент {m.sum():,}: " + "; ".join(s), flush=True)


def per_feed(off, y, X, sel_feeds):
    rows = []
    for r in sel_feeds:
        a, b = off[r], off[r + 1]
        yy = y[a:b]
        if yy.sum() == 0 or b - a < 3:
            continue
        d = {}
        for j in FE:
            xx = X[a:b, j].astype(np.float64)
            sd = xx.std()
            d[j] = 0.0 if sd < 1e-6 else ((xx - xx.mean()) / sd)[yy > 0].mean()
        rows.append((float(np.expm1(X[a, 1])), d))
    return rows


tr_rank, tr_rand = [], []
for f in parts(DATA, "train")[::8]:
    fid, off, y, X, hasf = collect("train", f, "")
    ii = np.searchsorted(rq_fid, fid)
    q = rq_q[np.minimum(ii, len(rq_q) - 1)]
    tr_rank += per_feed(off, y, X, np.flatnonzero(hasf & (q < 0.5)))
    tr_rand += per_feed(off, y, X, np.flatnonzero(hasf & (q > 0.9)))
report("train, ленты ранкера (q < 0.5)", tr_rank)
report("train, случайные ленты (q > 0.9)", tr_rand)
for key in ("2", "3"):
    rows = []
    for f in parts(DATA, "val"):
        fid, off, y, X, hasf = collect("val", f, key)
        rows += per_feed(off, y, X, np.flatnonzero(hasf))
    report(f"val, окно {key}", rows)
