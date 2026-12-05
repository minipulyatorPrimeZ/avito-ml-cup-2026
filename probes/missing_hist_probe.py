"""04.12 H31 mechanism check: history events WITHOUT item embedding (14% of history; item unpublished by the snapshot) are masked
entirely in nn_rank (h_mask &= hemb >= 0) — their category, type, source and recency are lost.  Hypothesis: a recent strong action
(contact / favourite) on an item that is now gone (sold) signals open intent in that category.
On val over the eq_kd7 student pool: (1) composition of missing vs present events by type/source/position;
(2) calibration (actual / expected clicks, expected = softmax(pool) * K) by features of missing events in the candidate's category,
with the same features from present events as control; (3) post-hoc within-feed conditional logit (2 folds): base vs + present-cat
features (control) vs + missing-cat features."""
import glob
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

torch.set_num_threads(6)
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
m = np.maximum.reduceat(s, start)
e = np.exp(s - m[g])
p = e / np.add.reduceat(e, start)[g]
expct = p * K[g]

# raw val: per feed history + candidate categories
HK = ["history__item_id__embedding_idx", "history__category_id", "history__event_type", "history__event_source"]
feed_hist = {}
cand_cat = {}
day = {}
for path in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(path, columns=["feed_id", "timestamp", "item_id", "category_id"] + HK)
    fids = t.column("feed_id").to_numpy()
    ts = t.column("timestamp").to_numpy()
    cols = {k: t.column(k).to_pylist() for k in HK}
    ii = t.column("item_id").to_pylist()
    cc = t.column("category_id").to_pylist()
    for j, fid in enumerate(fids):
        fid = int(fid)
        day[fid] = int((ts[j] + 3 * 3600) // 86400 - 20702)
        feed_hist[fid] = tuple(np.asarray(cols[k][j]) for k in HK)
        cand_cat[fid] = dict(zip(ii[j], cc[j]))
print("feeds loaded", len(feed_hist), flush=True)

# composition
allm = np.concatenate([h[0] < 0 for h in feed_hist.values()])
allt = np.concatenate([h[2] for h in feed_hist.values()])
alls = np.concatenate([h[3] for h in feed_hist.values()])
allpos = np.concatenate([np.arange(len(h[0])) for h in feed_hist.values()])
print(f"history events {len(allm)}, missing {allm.mean():.4f}")
for tval in np.unique(allt):
    mm = allt == tval
    print(f"  type {tval}: share {mm.mean():.4f}, missing rate {allm[mm].mean():.3f}")
for sval in np.unique(alls):
    mm = alls == sval
    print(f"  source {sval}: share {mm.mean():.4f}, missing rate {allm[mm].mean():.3f}")
for lo, hi in [(0, 5), (5, 20), (20, 50), (50, 100), (100, 256)]:
    mm = (allpos >= lo) & (allpos < hi)
    print(f"  pos [{lo},{hi}): missing rate {allm[mm].mean():.3f}")

# per-candidate features from missing / present events in the candidate's category
NF = 6
Fm = np.zeros((len(f), NF))
Fp = np.zeros((len(f), NF))
STRONG = None  # filled after looking at types: use all non-1 types as "strong" proxy below
for k, a in enumerate(start):
    fid = int(f[a])
    he, hc, ht, hs = feed_hist[fid]
    miss = he < 0
    cc = cand_cat[fid]
    cats = np.array([cc[int(x)] for x in it[a:a + ln[k]]])
    pos = np.arange(len(he))
    w = 0.9 ** pos
    for M_, F_ in ((miss, Fm), (~miss, Fp)):
        if M_.sum() == 0:
            continue
        hcm, htm, posm, wm = hc[M_], ht[M_], pos[M_], w[M_]
        for c in np.unique(cats):
            sel = hcm == c
            if not sel.any():
                continue
            rows = np.flatnonzero(cats == c) + a
            F_[rows, 0] = np.log1p(sel.sum())                      # count in category
            F_[rows, 1] = wm[sel].sum()                            # recency-weighted count
            F_[rows, 2] = 1.0 / (1.0 + posm[sel].min())            # recency of the latest event
            F_[rows, 3] = np.log1p((sel & (htm != 1)).sum())       # count of non-type-1 events
            F_[rows, 4] = (wm[sel] * (htm[sel] != 1)).sum()        # recency-weighted non-type-1
            F_[rows, 5] = float((posm[sel] < 20).any())            # any in the 20 newest
print("features done", flush=True)

# calibration by missing-event features (actual / expected)
for name, F_ in (("missing", Fm), ("present", Fp)):
    print(f"calibration by {name}-event features in the candidate's category:")
    for j, nm in [(0, "count"), (2, "recency"), (4, "rw non-type1"), (5, "in newest 20")]:
        v = F_[:, j]
        qs = [0.0] + list(np.unique(np.quantile(v[v > 0], [0.5, 0.8, 0.95]))) if (v > 0).any() else [0.0]
        edges = [-1e-9, 1e-12] + qs[1:] + [1e9]
        msg = f"  {nm:14s}"
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = (v > lo) & (v <= hi) if lo >= 0 else (v <= hi)
            if mm.sum() < 500:
                continue
            msg += f" | ({lo:.3g},{hi:.3g}] rows {mm.sum()} clicks {int(y[mm].sum())} A/E {y[mm].sum() / expct[mm].sum():.3f}"
        print(msg)
    # conditional on no present event in the category (where the model has no category history)
if True:
    nopres = Fp[:, 0] == 0
    for j, nm in [(0, "count"), (5, "in newest 20")]:
        v = Fm[:, j]
        mm1 = nopres & (v > 0)
        mm0 = nopres & (v == 0)
        print(f"  [no present event in category] missing {nm} > 0: rows {mm1.sum()} clicks {int(y[mm1].sum())} A/E {y[mm1].sum() / max(expct[mm1].sum(), 1e-9):.3f}"
              f"; = 0: A/E {y[mm0].sum() / expct[mm0].sum():.3f}")

# post-hoc within-feed conditional logit, 2 folds by feed hash
fday = np.array([day[int(x)] for x in f[start]])
fold = (f[start] * 2654435761 % 2**32) % 2


def wz(X):
    mu = np.stack([np.bincount(g, X[:, k]) / ln for k in range(X.shape[1])], 1)
    return X - mu[g]


lp = np.log(p)
A = lp[:, None]
B = np.concatenate([A, wz(Fp)], 1)
C = np.concatenate([A, wz(Fm)], 1)
Dm = np.concatenate([A, wz(Fp), wz(Fm)], 1)


def fit(Z, feeds_mask_rows):
    Zt = torch.tensor(Z[feeds_mask_rows], dtype=torch.float64)
    yt = torch.tensor(y[feeds_mask_rows], dtype=torch.float64)
    gl = torch.tensor(np.unique(g[feeds_mask_rows], return_inverse=True)[1])
    n = int(gl.max()) + 1
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w[0] = 1.0
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = Zt @ w
        mx = torch.full((n,), -1e9, dtype=torch.float64).scatter_reduce(0, gl, lg.detach(), reduce="amax")
        lse = torch.log(torch.zeros(n, dtype=torch.float64).index_add(0, gl, torch.exp(lg - mx[gl]))) + mx
        ys = torch.zeros(n, dtype=torch.float64).index_add(0, gl, yt)
        tl = torch.zeros(n, dtype=torch.float64).index_add(0, gl, yt * lg)
        ok = ys > 0
        loss = (lse[ok] - tl[ok] / ys[ok]).mean() + 1e-4 * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


res = {}
for nm, Z in (("base", A), ("+present", B), ("+missing", C), ("+both", Dm)):
    nd = np.zeros(nf)
    for k in (0, 1):
        trr = fold[g] != k
        ter = fold[g] == k
        w = fit(Z, trr) if nm != "base" else np.array([1.0])
        if k == 0 and nm != "base":
            print(f"  {nm} weights (fold 0): {np.round(w, 3)}")
        ff_, ndk = ndcg_per_feed(f[ter], Z[ter] @ w, y[ter])
        nd[fold == k] = ndk
    res[nm] = nd
    print(f"{nm}: NDCG {nd.mean():.5f}", flush=True)
for a_, b_ in (("+present", "base"), ("+missing", "base"), ("+both", "+present")):
    d = res[a_] - res[b_]
    msg = f"{a_} - {b_}: all {d.mean():+.5f} ± {d.std() / np.sqrt(nf):.5f}"
    for dd in (16, 18):
        mm = fday == dd
        msg += f"; d{dd} {d[mm].mean():+.5f} ± {d[mm].std() / np.sqrt(mm.sum()):.5f}"
    print(msg)
