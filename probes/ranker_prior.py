"""Мнение боевого ранкера о товаре: средний относительный ранг товара в лентах ранкера train (0 = наверху, 1 = внизу).
Ленты ранкера: q < 0.5 (feeds/rnd.npz). Относительный ранг = ранг pos внутри ленты / (длина - 1).
Проверка на val поверх лучшей сети nn_pair12_s36: покрытие, лифт CTR по корзинам, поправка z(сеть) + b * признак
(b по половине пользователей, проверка на другой). Для честности считаем по всем дням train (val/test позже train)."""
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

T0 = time.time()
DATA = r"D:\avitoTech\competition\competition"
z = np.load(r"D:\avitoTech\feats\rnd.npz")
NMAX = 1 << 27
S = np.zeros(NMAX, np.float64)      # сумма относительных рангов
N = np.zeros(NMAX, np.float32)      # число показов в лентах ранкера
T = np.zeros(NMAX, np.float32)      # из них в топ-10% ленты
for k, f in enumerate(parts(DATA, "train")):
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos"])
    q = z["q"][np.searchsorted(z["feed_id"], t.column("feed_id").to_numpy())]
    ic, pc = t.column("item_id").combine_chunks(), t.column("pos").combine_chunks()
    ln = ic.value_lengths().to_numpy()
    it = ic.values.to_numpy().astype(np.int64)
    ps = pc.values.to_numpy().astype(np.int64)
    fid = np.repeat(np.arange(len(ln)), ln)
    keep = np.repeat((q < 0.5) & (ln >= 10), ln)
    o = np.lexsort((ps, fid))
    rk = np.empty(len(ps), np.float64)
    st = np.r_[0, np.cumsum(ln)[:-1]]
    rk[o] = np.arange(len(ps)) - np.repeat(st, ln)
    rel = rk / np.maximum(np.repeat(ln, ln) - 1, 1)
    m = keep & (it > 0) & (it < NMAX)
    np.add.at(S, it[m], rel[m])
    np.add.at(N, it[m], 1)
    np.add.at(T, it[m], (rel[m] <= 0.1).astype(np.float32))
    if k % 128 == 0:
        print(f"[{time.time() - T0:5.0f}s] файл {k + 1}/512", flush=True)
print(f"товаров с показами в лентах ранкера: {(N > 0).sum():,}", flush=True)
# val
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "user_id", "item_id", "target", "timestamp"]) for f in parts(DATA, "val")])
ic = t.column("item_id").combine_chunks()
ln = ic.value_lengths().to_numpy()
it = ic.values.to_numpy().astype(np.int64)
y = t.column("target").combine_chunks().values.to_numpy().astype(np.float64)
fe = np.repeat(t.column("feed_id").to_numpy(), ln)
us = np.repeat(t.column("user_id").to_numpy(), ln)
day = np.repeat((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702, ln)
n = N[it].astype(np.float64)
K = 5.0
prior_mean = 0.5
mr = (S[it] + K * prior_mean) / (n + K)                 # сглаженный средний относительный ранг
top = (T[it] + K * 0.1) / (n + K)
has = n > 0
base = y.mean()
print(f"val: кандидатов {len(it):,}; товар показывался в лентах ранкера: {has.mean():.3f}")
for lo, hi in ((0, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.55), (0.55, 0.7), (0.7, 1.01)):
    mm = has & (mr >= lo) & (mr < hi)
    print(f"  средний ранг [{lo:.2f},{hi:.2f}): доля {mm.mean():.3f}, лифт CTR {y[mm].mean() / base:.2f}")
print(f"  не показывался: доля {(~has).mean():.3f}, лифт {y[~has].mean() / base:.2f}")
# поправка поверх сети
p = pq.read_table(r"D:\avitoTech\competition\runs\nn_pair12_s36\val_pred.parquet").to_pandas()
key = p.feed_id.values.astype(np.int64) * (1 << 31) + p.item_id.values
kk = fe.astype(np.int64) * (1 << 31) + it
o = np.argsort(key)
s = p.score.values[o][np.searchsorted(key[o], kk)].astype(np.float64)
st = np.r_[0, np.flatnonzero(fe[1:] != fe[:-1]) + 1]
g = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(fe)]))
cnt = np.bincount(g)
mu = np.bincount(g, s) / cnt
sd = np.sqrt(np.bincount(g, (s - mu[g]) ** 2) / cnt)
zs = (s - mu[g]) / (sd[g] + 1e-9)
x1 = np.where(has, 0.5 - mr, 0.0)                         # выше = ранкер ставит наверх
x2 = np.where(has, top - 0.1, 0.0)
half_feed = ((us[st].astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32) >> np.uint64(7)).astype(np.int64) & 1
f0, nd0 = ndcg_per_feed(fe, zs, y)
hmap = dict(zip(fe[st].tolist(), half_feed.tolist()))
dmap = dict(zip(fe[st].tolist(), day[st].tolist()))
hf = np.array([hmap[v] for v in f0.tolist()])
dd = np.array([dmap[v] for v in f0.tolist()])
for nm, x in (("средний ранг", x1), ("доля топ-10%", x2)):
    best = {}
    for h in (0, 1):
        sc = []
        for b in (0, 0.5, 1, 2, 4, 8):
            _, nd = ndcg_per_feed(fe, zs + b * x, y)
            sc.append((nd[hf == h].mean(), b))
        best[h] = max(sc)[1]
    for h in (0, 1):
        b = best[1 - h]
        _, nd = ndcg_per_feed(fe, zs + b * x, y)
        d = (nd - nd0)[hf == h]
        dh = dd[hf == h]
        print(f"{nm}: половина {h}, b по другой = {b}: прирост {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[dh == 16].mean():+.4f}, д18 {d[dh == 18].mean():+.4f})", flush=True)
