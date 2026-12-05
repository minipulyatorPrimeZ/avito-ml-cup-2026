"""04.12 H30 mechanism check: NDCG-consistency of the training target.
Our ListNet target y_i/K (K = clicks in feed) makes the softmax estimate mu_i = E[y_i/K | x]; the NDCG-optimal order sorts by
eta_i = E[y_i/IDCG(K) | x] (Ravikumar, Tewari, Yang 2011).  eta_i/mu_i = r_i = E_w[phi(K) | y_i = 1, x], phi(K) = K/IDCG(K), weight 1/K.
r_i varies within a feed only if clicks are dependent (co-click clusters vs single-target items).
Post-hoc: s' = T*s + lam*log g(x), g = weighted regression of phi(K) on positive rows (weight 1/K), 2-fold cross-fit by feed hash on val.
Also descriptive stats: K distribution, spread of g within feeds."""
import glob
import sys

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

RUNS = ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_all_e10_s95", "nn_hz_lead_kd_e10_s96",
        "nn_hz_lead_kd_all_e10_s97", "nn_hz_lead_kd_b4_e10_s98", "nn_hz_lead_kd_all_e10_s99"]
R = r"D:\avitoTech\competition\runs"


def load(run):
    t = pq.read_table(f"{R}\\{run}\\val_pred.parquet", columns=["feed_id", "item_id", "target", "score"])
    f, it = t.column("feed_id").to_numpy().astype(np.int64), t.column("item_id").to_numpy().astype(np.int64)
    o = np.lexsort((it, f))
    return f[o], it[o], t.column("target").to_numpy()[o].astype(np.float64), t.column("score").to_numpy()[o].astype(np.float64)


f, it, y, s = load(RUNS[0])
for r in RUNS[1:]:
    f2, it2, _, s2 = load(r)
    assert (f2 == f).all() and (it2 == it).all()
    s += s2
s /= len(RUNS)
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
ln = np.diff(np.r_[start, len(f)])
g = np.repeat(np.arange(len(start)), ln)
nf = len(start)
K = np.bincount(g, y)
D = 1.0 / np.log2(np.arange(2, 400))
IDCG = np.r_[1.0, np.cumsum(D)]          # IDCG[k] for k>=1 ; index 0 unused
IDCG[0] = 1.0
phi = np.where(K > 0, K / IDCG[np.maximum(K, 1).astype(int)], 1.0)
print("feeds", nf, "K dist:", {k: round(float((K == k).mean()), 3) for k in range(0, 6)}, ">=6", round(float((K >= 6).mean()), 3))
print("mean K", K.mean().round(3), "share of positives in K>=2 feeds", round(float((K[g] * y >= 2).sum() / y.sum()), 3))

# temperature calibration of the ensemble mean logit: maximise sum (y/K) log softmax(T s)
def lsm(v):
    m = np.maximum.reduceat(v, start)
    e = np.exp(v - m[g])
    return v - (np.log(np.add.reduceat(e, start)) + m)[g]


best = None
for T in [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.0]:
    ll = float((y / np.maximum(K, 1)[g] * lsm(T * s)).sum() / (K > 0).sum())
    print(f"T {T}: mean LL {ll:.5f}")
    if best is None or ll > best[1]:
        best = (T, ll)
T = best[0]
print("T*", T)

# features
FE_DROP = {"pop_cand", "pop_hist", "pop_cand_rk", "feed_id", "item_id", "user_id", "target", "pos"}
tabs = [pq.read_table(p) for p in sorted(glob.glob(r"D:\avitoTech\feats\val\*.parquet"))]
cols = [c for c in tabs[0].schema.names if c not in FE_DROP]
ff = np.concatenate([t.column("feed_id").to_numpy() for t in tabs]).astype(np.int64)
fi = np.concatenate([t.column("item_id").to_numpy() for t in tabs]).astype(np.int64)
o = np.lexsort((fi, ff))
assert (ff[o] == f).all() and (fi[o] == it).all()
X = np.stack([np.concatenate([t.column(c).to_numpy(zero_copy_only=False) for t in tabs]).astype(np.float64)[o] for c in cols], 1)
lp = lsm(T * s)
zs = (s - (np.bincount(g, s) / ln)[g]) / (np.sqrt(np.bincount(g, (s - (np.bincount(g, s) / ln)[g]) ** 2) / ln)[g] + 1e-9)
rank = np.empty(len(s))
for a, l in zip(start, ln):
    rank[a:a + l] = np.argsort(np.argsort(-s[a:a + l])) + 1
# category share of top-10 by score (co-click cluster proxy): within feed, how many of the top 10 share this item's category
cat = X[:, cols.index("category_id")]
Xa = np.column_stack([X, lp, zs, np.log(rank), np.log(ln[g])])
names = cols + ["lp", "zs", "logrank", "logM"]
day = {}
for p in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "timestamp"])
    for a, b in zip(t.column("feed_id").to_numpy(), t.column("timestamp").to_numpy()):
        day[int(a)] = int((b + 3 * 3600) // 86400 - 20702)
fday = np.array([day[int(x)] for x in f[start]])
fold = (f[start] * 2654435761 % 2**32) % 2
pos = y > 0
lg = np.zeros(len(s))
params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=6)
for k in (0, 1):
    trf = fold[g] != k
    m = trf & pos
    ds = lgb.Dataset(Xa[m], phi[g][m], weight=1.0 / K[g][m], categorical_feature=[names.index("category_id")], free_raw_data=False)
    bst = lgb.train(params, ds, num_boost_round=300)
    te = fold[g] == k
    lg[te] = np.log(np.clip(bst.predict(Xa[te]), 1.0, None))
    if k == 0:
        imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:12]
        print("top gain:", [(n, int(v)) for v, n in imp])
# within-feed spread of log g
mu_l = np.bincount(g, lg) / ln
sd_l = np.sqrt(np.bincount(g, (lg - mu_l[g]) ** 2) / ln)
print(f"log g: mean {lg.mean():.4f}, within-feed sd mean {sd_l.mean():.4f}, p90 {np.quantile(sd_l, 0.9):.4f}")
print(f"held-out fit: corr(phi, g) on positives {np.corrcoef(phi[g][pos], np.exp(lg[pos]))[0, 1]:.4f}")

base = ndcg_per_feed(f, s, y)[1]
print(f"base NDCG {base.mean():.5f}")
for lam in [0.5, 1.0, 1.5, 2.0, 3.0]:
    nd = ndcg_per_feed(f, T * s + lam * lg, y)[1]
    d = nd - base
    msg = f"lam {lam}: NDCG {nd.mean():.5f}  diff {d.mean():+.5f} ± {d.std() / np.sqrt(nf):.5f}"
    for dd in (16, 18):
        mm = fday == dd
        msg += f"; d{dd} {d[mm].mean():+.5f} ± {d[mm].std() / np.sqrt(mm.sum()):.5f}"
    print(msg, flush=True)
