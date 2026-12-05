"""04.12 H29 check: is the score's dependence on candidate features modulated by feed length M (the network's softmax attention is
blind to set size, and hz xcols carry no count)?  Post-hoc on val over the eq_kd7 pool: within-feed conditional logit with
(a) base z_ens; (b) + main effects of features (control); (c) + log(M)-interactions of z_ens and of the features.
2-fold by feed hash, NDCG on held-out half, paired by feed. Prints gains c − b and b − a by day."""
import glob
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
_argv = sys.argv[:]
sys.argv = sys.argv[:1]
import paired_v2 as pv  # noqa: E402
sys.argv = _argv
from common import ndcg_per_feed  # noqa: E402

torch.set_num_threads(4)
RUNS = ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_all_e10_s95", "nn_hz_lead_kd_e10_s96",
        "nn_hz_lead_kd_all_e10_s97", "nn_hz_lead_kd_b4_e10_s98", "nn_hz_lead_kd_all_e10_s99"]
FE = ["f1", "f2", "f3", "f4", "f5", "user_cos", "h_max", "h_max5", "h_mean20", "h_argmax_rec", "cat_share", "cat_cnt20",
      "cat_first", "cat_feed_share", "feed_centroid_cos", "item_norm"]

f, y, z, it = pv.load(RUNS[0], "val_pred.parquet")
s = z.copy()
for r in RUNS[1:]:
    f2, _, z2, it2 = pv.load(r, "val_pred.parquet")
    assert (f2 == f).all() and (it2 == it).all()
    s += z2
# features from feats/val, aligned on (feed_id, item_id)
tabs = [pq.read_table(p, columns=FE + ["feed_id", "item_id", "n_cand"]) for p in sorted(glob.glob(r"D:\avitoTech\feats\val\*.parquet"))]
ff = np.concatenate([t.column("feed_id").to_numpy() for t in tabs]).astype(np.int64)
fi = np.concatenate([t.column("item_id").to_numpy() for t in tabs]).astype(np.int64)
o = np.lexsort((fi, ff))
assert (ff[o] == f).all() and (fi[o] == it).all(), "alignment"
X = np.stack([np.concatenate([t.column(c).to_numpy(zero_copy_only=False) for t in tabs]).astype(np.float64)[o] for c in FE], 1)
X = np.nan_to_num(X)
M = np.concatenate([t.column("n_cand").to_numpy() for t in tabs]).astype(np.float64)[o]
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
ln = np.diff(np.r_[start, len(f)])
g = np.repeat(np.arange(len(start)), ln)
# within-feed standardisation of features
mu = np.stack([np.bincount(g, X[:, k]) / ln for k in range(X.shape[1])], 1)
sd = np.sqrt(np.stack([np.bincount(g, (X[:, k] - mu[g, k]) ** 2) / ln for k in range(X.shape[1])], 1))
Xz = (X - mu[g]) / (sd[g] + 1e-6)
lm = np.log(ln)[g]
lm = (lm - lm.mean()) / lm.std()
sz = s / len(RUNS)
A = sz[:, None]
B = np.concatenate([A, Xz], 1)
C = np.concatenate([B, lm[:, None] * A, lm[:, None] * Xz], 1)
day = {}
for p in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "timestamp"])
    for a, b in zip(t.column("feed_id").to_numpy(), t.column("timestamp").to_numpy()):
        day[int(a)] = int((b + 3 * 3600) // 86400 - 20702)
fday = np.array([day[int(x)] for x in f[start]])
fold = (np.asarray(f[start], np.int64) * 2654435761 % 2**32) % 2


def fit(Z, feeds):
    rows = np.isin(g, feeds)
    Zt = torch.tensor(Z[rows], dtype=torch.float64)
    yt = torch.tensor(y[rows], dtype=torch.float64)
    gl = torch.tensor(np.unique(g[rows], return_inverse=True)[1])
    nf = int(gl.max()) + 1
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w[0] = 1.0
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = Zt @ w
        m = torch.full((nf,), -1e9, dtype=torch.float64).scatter_reduce(0, gl, lg.detach(), reduce="amax")
        lse = torch.log(torch.zeros(nf, dtype=torch.float64).index_add(0, gl, torch.exp(lg - m[gl]))) + m
        ys = torch.zeros(nf, dtype=torch.float64).index_add(0, gl, yt)
        tl = torch.zeros(nf, dtype=torch.float64).index_add(0, gl, yt * lg)
        ok = ys > 0
        loss = (lse[ok] - tl[ok] / ys[ok]).mean() + 1e-4 * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


res = {}
for nm, Z in [("a", A), ("b", B), ("c", C)]:
    nd = np.zeros(len(start))
    for k in (0, 1):
        tr = np.flatnonzero(fold != k)
        te = np.flatnonzero(fold == k)
        w = fit(Z, tr) if nm != "a" else np.array([1.0])
        rows = np.isin(g, te)
        _, ndk = ndcg_per_feed(f[rows], Z[rows] @ w, y[rows])
        nd[te] = ndk
    res[nm] = nd
    print(nm, "NDCG", round(nd.mean(), 5), flush=True)
for a, b in [("b", "a"), ("c", "b")]:
    d = res[a] - res[b]
    msg = f"{a} - {b}: all {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}"
    for dd in (16, 18):
        m = fday == dd
        msg += f"; d{dd} {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f}"
    print(msg)
