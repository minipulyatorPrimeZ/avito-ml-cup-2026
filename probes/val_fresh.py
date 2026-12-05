"""Свежие статистики из меток val: CTR товара по ленте дня 16 -> признак для кандидатов дня 18 (2 дня спустя, как val -> начало test).
Поправка z(сеть) + b * признак: b по половине пользователей дня 18, проверка на другой. Плюс покрытие: доля кандидатов дня 18 (и test),
встречавшихся кандидатами в дне 16 (в val)."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

DATA = r"D:\avitoTech\competition\competition"
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target"]) for f in parts(DATA, "val")])
ic = t.column("item_id").combine_chunks()
ln = ic.value_lengths().to_numpy()
item = ic.values.to_numpy().astype(np.int64)
y = t.column("target").combine_chunks().values.to_numpy().astype(np.float64)
feed = np.repeat(t.column("feed_id").to_numpy(), ln)
user = np.repeat(t.column("user_id").to_numpy(), ln)
day = np.repeat((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702, ln)
d16, d18 = day == 16, day == 18
# статистика дня 16
u, inv = np.unique(item[d16], return_inverse=True)
n16 = np.bincount(inv).astype(np.float64)
c16 = np.bincount(inv, y[d16])
j = np.searchsorted(u, item)
j = np.minimum(j, len(u) - 1)
hit = (u[j] == item) & d18
print(f"кандидатов дня 18: {d18.sum():,}; товар был кандидатом в день 16: {hit[d18].mean():.3f}; CTR дня 16: {y[d16].mean():.4f}")
prior = y[d16].mean()
K = 20.0
ctr = np.where(hit, (c16[j] + K * prior) / (n16[j] + K), prior)
lctr = np.log(ctr / prior)
nshow = np.where(hit, np.log1p(n16[j]), 0)
# лифт по корзинам
for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 1e9)):
    m = d18 & hit & (n16[j] >= lo) & (n16[j] < hi)
    if m.sum() > 500:
        mm = m & (c16[j] > 0)
        print(f"  показов в день 16 [{lo},{hi}): доля {m.sum() / d18.sum():.3f}; CTR дня 18 {y[m].mean():.4f} (из них кликали в день 16: доля {mm.sum() / max(m.sum(), 1):.3f}, CTR {y[mm].mean() if mm.sum() else float('nan'):.4f})")
print(f"  нет в дне 16: CTR {y[d18 & ~hit].mean():.4f}")
# сеть
p = pq.read_table(r"D:\avitoTech\competition\runs\nn_pair12_e12\val_pred.parquet").to_pandas()
key = p.feed_id.values.astype(np.int64) * (1 << 31) + p.item_id.values
kk = feed.astype(np.int64) * (1 << 31) + item
o = np.argsort(key)
s = p.score.values[o][np.searchsorted(key[o], kk)].astype(np.float64)
m = d18
f_, s_, y_, l_, u_ = feed[m], s[m], y[m], lctr[m], user[m]
st = np.r_[0, np.flatnonzero(f_[1:] != f_[:-1]) + 1]
g = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(f_)]))
mu = np.bincount(g, s_) / np.bincount(g)
sd = np.sqrt(np.bincount(g, (s_ - mu[g]) ** 2) / np.bincount(g))
z = (s_ - mu[g]) / (sd[g] + 1e-9)
half = ((np.asarray(u_).astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32) >> np.uint64(7)).astype(np.int64) & 1
fu, nd0 = ndcg_per_feed(f_, z, y_)
hmap = dict(zip(f_[st].tolist(), half[st].tolist()))
hf = np.array([hmap[x] for x in fu.tolist()])
best = {}
for hh in (0, 1):
    sc = []
    for b in (0, 0.1, 0.2, 0.4, 0.8, 1.6):
        _, nd = ndcg_per_feed(f_, z + b * l_, y_)
        sc.append((nd[hf == hh].mean(), b))
    best[hh] = max(sc)[1]
for hh in (0, 1):
    b = best[1 - hh]
    _, nd = ndcg_per_feed(f_, z + b * l_, y_)
    d = (nd - nd0)[hf == hh]
    print(f"половина {hh}: b по другой половине = {b}; прирост NDCG {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
# покрытие test кандидатами val
tt = pa.concat_tables([pq.read_table(f, columns=["item_id"]) for f in parts(DATA, "test")])
ti = tt.column("item_id").combine_chunks().values.to_numpy().astype(np.int64)
uv = np.unique(item)
print(f"test: кандидатов {len(ti):,}; товар был кандидатом в val: {np.isin(ti, uv).mean():.3f}")
