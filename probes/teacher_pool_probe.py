# -*- coding: utf-8 -*-
"""02.12, проверка теории п. 4а: как собирать мягкую цель учителя из 7 hz-сетей.
(a) как сейчас в 27_teacher.py: сумма z-score в ленте × масштаб a;  (b) среднее сырых логитов × масштаб a;
(c) среднее логитов, центрированных в ленте, после деления каждой сети на её общий разброс (без поленточной нормировки).
Мера — правдоподобие кликов val: средняя по лентам log softmax позитивов (нат на ленту). Масштаб подбирается на одном дне, меряется на другом.
Чем выше — тем ближе мягкая цель к настоящему распределению выбора."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar

RUNS = Path(r"D:/avitoTech/competition/runs")
runs = [Path(r).name for r in json.load(open(RUNS / "eq_hz7" / "blend.json"))["runs"]]
t0 = pq.read_table(RUNS / runs[0] / "val_pred.parquet").to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o].astype(np.float64)
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
npos = np.bincount(g, y, F)
# день ленты
VAL = Path(r"D:/avitoTech/competition/competition/val/impressions")
fd = {}
for p in sorted(VAL.glob("*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "timestamp"]).to_pandas()
    fd.update(dict(zip(t.feed_id.values, (t.timestamp.values + 3 * 3600) // 86400 - 20702)))
day = np.array([fd[x] for x in f[st]])

S = []
for r in runs:
    t = pq.read_table(RUNS / r / "val_pred.parquet").to_pandas()
    assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0), r
    S.append(t.score.values[o].astype(np.float64))
S = np.array(S)
mu = lambda x: np.bincount(g, x, F) / n
def zf(x):
    m = mu(x); v = np.bincount(g, (x - m[g]) ** 2, F) / np.maximum(n - 1, 1)
    return (x - m[g]) / (np.sqrt(v[g]) + 1e-9)

print("разброс сырых логитов в ленте (ср. std по лентам) по сетям:", np.round([np.sqrt(np.bincount(g, (s - mu(s)[g]) ** 2, F) / n).mean() for s in S], 3))
cand = {
    "a: сумма z-score (как сейчас)": sum(zf(s) for s in S),
    "b: среднее сырых логитов": S.mean(0),
    "c: среднее логитов / общий разброс сети": np.mean([(s - mu(s)[g]) / np.std(s - mu(s)[g]) for s in S], 0),
}


def ll(x, a, m):
    """средняя по лентам маски m log-вероятность позитивов (на позитив) при логитах a·x"""
    z = a * x; mx = np.maximum.reduceat(z, st)
    lse = np.log(np.bincount(g, np.exp(z - mx[g]), F)) + mx
    lp = np.bincount(g, y * (z - lse[g]), F) / np.maximum(npos, 1)
    k = m & (npos > 0)
    return lp[k].mean()


print(f"{'способ':42s} {'a(д16)':>7s} {'LL д18':>8s} {'a(д18)':>7s} {'LL д16':>8s} {'LL ср.':>8s}")
for nm, x in cand.items():
    out = []
    for fit, ev in ((16, 18), (18, 16)):
        a = minimize_scalar(lambda a: -ll(x, a, day == fit), bounds=(0.01, 20), method="bounded").x
        out += [a, ll(x, a, day == ev)]
    print(f"{nm:42s} {out[0]:7.3f} {out[1]:8.4f} {out[2]:7.3f} {out[3]:8.4f} {(out[1] + out[3]) / 2:8.4f}")
# поленточная разница b − a: где теряет z-score
xa, xb = cand["a: сумма z-score (как сейчас)"], cand["b: среднее сырых логитов"]
aa = minimize_scalar(lambda a: -ll(xa, a, day > 0), bounds=(0.01, 20), method="bounded").x
ab = minimize_scalar(lambda a: -ll(xb, a, day > 0), bounds=(0.01, 20), method="bounded").x
sd = np.sqrt(np.bincount(g, (xb - mu(xb)[g]) ** 2, F) / n)
q = np.quantile(sd, [0.25, 0.5, 0.75])
print("разброс среднего логита в ленте, квартили:", np.round(q, 3), "(z-score делает его одинаковым во всех лентах)")
# масштаб: одна сеть и 3 сети (сырые логиты) — чтобы сравнить +разницу способов с выигрышем ансамбля в качестве мягкой цели
for nm, x in (("одна сеть s86", S[0]), ("3 сети (среднее логитов)", S[:3].mean(0)), ("7 сетей (среднее логитов)", S.mean(0))):
    a = minimize_scalar(lambda a: -ll(x, a, day == 16), bounds=(0.01, 20), method="bounded").x
    b = minimize_scalar(lambda a: -ll(x, a, day == 18), bounds=(0.01, 20), method="bounded").x
    print(f"{nm:30s} LL {(ll(x, a, day == 18) + ll(x, b, day == 16)) / 2:.4f}")
