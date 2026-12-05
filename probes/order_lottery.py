"""04.12: value of the hidden display order (irreducible for val/test, where rows are shuffled).
On random-order train feeds (q > 0.9) of the 32 OOF files: student OOF score s (mean of s93, s94, s96) vs s + display-position terms
(conditional logit, 2 folds by feed hash). The NDCG difference is information that no model can use on test.
Also: is the clicked item displayed earlier than its same-category competitors with similar score ('first acceptable' choice)?"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

torch.set_num_threads(6)
R = r"D:\avitoTech\competition\runs"
OOF = ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_e10_s96"]
z = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))

F, IT, S, Y, P, C = [], [], [], [], [], []
for path in sorted(glob.glob(f"{R}\\{OOF[0]}\\oof_train\\*.parquet")):
    name = os.path.basename(path)
    sc = None
    for r in OOF:
        t = pq.read_table(f"{R}\\{r}\\oof_train\\{name}", columns=["feed_id", "item_id", "score"])
        ff, ii = t.column("feed_id").to_numpy().astype(np.int64), t.column("item_id").to_numpy().astype(np.int64)
        o = np.lexsort((ii, ff))
        if sc is None:
            ff0, ii0, sc = ff[o], ii[o], t.column("score").to_numpy()[o].astype(np.float64)
        else:
            assert (ff[o] == ff0).all() and (ii[o] == ii0).all()
            sc += t.column("score").to_numpy()[o]
    raw = pq.read_table(r"D:\avitoTech\competition\competition\train\impressions\\" + name,
                        columns=["feed_id", "item_id", "target", "pos", "category_id"])
    keep = np.array([qmap.get(int(x), 0.0) > 0.9 for x in raw.column("feed_id").to_numpy()])
    raw = raw.filter(keep)
    rf = np.repeat(raw.column("feed_id").to_numpy(), [len(x) for x in raw.column("item_id").to_pylist()]).astype(np.int64)
    ri = np.concatenate([np.asarray(x) for x in raw.column("item_id").to_pylist()]).astype(np.int64)
    ry = np.concatenate([np.asarray(x) for x in raw.column("target").to_pylist()]).astype(np.float64)
    rp = np.concatenate([np.asarray(x) for x in raw.column("pos").to_pylist()]).astype(np.int64)
    rc = np.concatenate([np.asarray(x) for x in raw.column("category_id").to_pylist()]).astype(np.int64)
    o = np.lexsort((ri, rf))
    rf, ri, ry, rp, rc = rf[o], ri[o], ry[o], rp[o], rc[o]
    m = np.isin(ff0, np.unique(rf))
    a_f, a_i, a_s = ff0[m], ii0[m], sc[m] / len(OOF)
    assert len(a_f) == len(rf) and (a_f == rf).all() and (a_i == ri).all(), name
    F.append(rf); IT.append(ri); S.append(a_s); Y.append(ry); P.append(rp); C.append(rc)
f, it, s, y, pos, cat = map(np.concatenate, (F, IT, S, Y, P, C))
o = np.lexsort((it, f))
f, it, s, y, pos, cat = f[o], it[o], s[o], y[o], pos[o], cat[o]
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
ln = np.diff(np.r_[start, len(f)])
g = np.repeat(np.arange(len(start)), ln)
K = np.bincount(g, y)
ok = K[g] > 0
print(f"random feeds {len(start)}, with click {(K > 0).sum()}, rows {len(f)}", flush=True)
f, it, s, y, pos, cat = f[ok], it[ok], s[ok], y[ok], pos[ok], cat[ok]
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
ln = np.diff(np.r_[start, len(f)])
g = np.repeat(np.arange(len(start)), ln)
nf = len(start)
# display rank inside the logged feed
rk = np.empty(len(f))
for k, a in enumerate(start):
    b = a + ln[k]
    rk[a:b] = np.argsort(np.argsort(pos[a:b]))
M = ln[g].astype(np.float64)
fe = M - 1 - rk
rel = rk / np.maximum(M - 1, 1)
PF = np.column_stack([fe == 0, fe == 1, fe == 2, (fe >= 3) & (fe < 6), np.log1p(rk), rel, np.log1p(fe)]).astype(np.float64)
mu = np.stack([np.bincount(g, PF[:, k]) / ln for k in range(PF.shape[1])], 1)
PFw = PF - mu[g]
fold = (f[start] * 2654435761 % 2**32) % 2


def fit(Z, rows):
    Zt = torch.tensor(Z[rows], dtype=torch.float64)
    yt = torch.tensor(y[rows], dtype=torch.float64)
    gl = torch.tensor(np.unique(g[rows], return_inverse=True)[1])
    n = int(gl.max()) + 1
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w[0] = 1.0
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = Zt @ w
        mx = torch.full((n,), -1e9, dtype=torch.float64).scatter_reduce(0, gl, lg.detach(), reduce="amax")
        lse = torch.log(torch.zeros(n, dtype=torch.float64).index_add(0, gl, torch.exp(lg - mx[gl]))) + mx
        ys = torch.zeros(n, dtype=torch.float64).index_add(0, gl, yt)
        tl = torch.zeros(n, dtype=torch.float64).index_add(0, gl, yt * lg)
        loss = (lse - tl / ys).mean() + 1e-5 * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


res = {}
for nm, Z in (("base", s[:, None]), ("+order", np.column_stack([s, PFw]))):
    nd = np.zeros(nf)
    for k in (0, 1):
        trr = fold[g] != k
        ter = fold[g] == k
        w = fit(Z, trr) if nm != "base" else np.array([1.0])
        if k == 0 and nm != "base":
            print("  weights:", np.round(w, 3))
        nd[fold == k] = ndcg_per_feed(f[ter], Z[ter] @ w, y[ter])[1]
    res[nm] = nd
    print(f"{nm}: NDCG {nd.mean():.5f}", flush=True)
d = res["+order"] - res["base"]
print(f"value of display order: {d.mean():+.5f} ± {d.std() / np.sqrt(nf):.5f}")
edges = [0, 30, 60, 100, 150, 1000]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ln >= lo) & (ln < hi)
    print(f"  M [{lo},{hi}): feeds {m.sum()}, base {res['base'][m].mean():.4f}, +order {res['+order'][m].mean():.4f}")
# 'first acceptable': clicked vs same-category items with higher-or-similar score — displayed earlier?
earlier, tot = 0, 0
earlier_any, tot_any = 0, 0
for k, a in enumerate(start):
    b = a + ln[k]
    yv, cv, sv, rv = y[a:b], cat[a:b], s[a:b], rk[a:b]
    for j in np.flatnonzero(yv > 0):
        comp = (cv == cv[j]) & (yv == 0) & (sv >= sv[j] - 0.5)
        earlier += (rv[j] < rv[comp]).sum()
        tot += comp.sum()
        comp2 = (yv == 0)
        earlier_any += (rv[j] < rv[comp2]).sum()
        tot_any += comp2.sum()
print(f"clicked displayed before same-category non-clicked competitors of similar/higher score: {earlier / max(tot, 1):.3f} (pairs {tot})")
print(f"clicked displayed before any non-clicked item: {earlier_any / max(tot_any, 1):.3f} (pairs {tot_any})")
