# -*- coding: utf-8 -*-
"""02.12: лучше ли логитный учитель, если добавить сети другой семьи (8 членов L8b: pair + трансформеры)? Мера — правдоподобие кликов val."""
import json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
RUNS = Path(r"D:/avitoTech/competition/runs")
hz = [Path(r).name for r in json.load(open(RUNS / "eq_hz7" / "blend.json"))["runs"]]
old = [Path(r).name for r in json.load(open(RUNS / "eq_L8b" / "blend.json"))["runs"]]
t0 = pq.read_table(RUNS / hz[0] / "val_pred.parquet").to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o].astype(np.float64)
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
npos = np.bincount(g, y, F)
def load(r):
    t = pq.read_table(RUNS / r / "val_pred.parquet").to_pandas()
    assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0), r
    x = t.score.values[o].astype(np.float64); return x - (np.bincount(g, x, F) / n)[g]
H = np.array([load(r) for r in hz]); L = np.array([load(r) for r in old])
def ll(x, a):
    z = a * x; mx = np.maximum.reduceat(z, st); lse = np.log(np.bincount(g, np.exp(z - mx[g]), F)) + mx
    lp = np.bincount(g, y * (z - lse[g]), F) / np.maximum(npos, 1); return lp[npos > 0].mean()
def best(x):
    r = minimize_scalar(lambda a: -ll(x, a), bounds=(0.05, 5), method="bounded"); return -r.fun, r.x
print("разброс логитов L8b-членов:", np.round([np.sqrt(np.bincount(g, s ** 2, F) / n).mean() for s in L], 3))
for nm, x in (("7 hz", H.mean(0)), ("8 L8b", L.mean(0)), ("7 hz + 8 L8b (по сети)", np.r_[H, L].mean(0)),
              ("0.75 hz + 0.25 L8b", 0.75 * H.mean(0) + 0.25 * L.mean(0)), ("0.5 hz + 0.5 L8b", 0.5 * H.mean(0) + 0.5 * L.mean(0))):
    v, a = best(x); print(f"{nm:28s} LL {v:.4f}  a {a:.3f}")
