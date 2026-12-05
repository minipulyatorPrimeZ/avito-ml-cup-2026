"""04.12 H32 mechanism check: substitution (nested logit) residual of the ensemble.
MNL/softmax: log P(i) = s_i - lse(s).  Nested logit with dissimilarity lam < 1: log P(i) = s_i/lam + (lam - 1)*IV_c - const,
IV_c = log sum_{j in c} exp(s_j/lam) — items in a crowded nest (many strong substitutes) are penalised.
Soft version: neighbourhood by embedding cosine, N_i = log sum_{j != i} exp(s_j) * exp(g*(cos_ij - 1)).
Post-hoc within-feed conditional logit on val over the eq_kd7 pool (2 folds by feed hash):
 base: s;  ctrl: s + log n_cat;  nest: s + IV_cat + log n_cat;  soft: s + N_10 + N_30 (+ relative forms);  all."""
import glob
import json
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
DATA = r"D:\avitoTech\competition\competition\val"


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

meta = json.loads(open(DATA + r"\item_embeddings\data.meta").read())
E = np.fromfile(DATA + r"\item_embeddings\data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
info = {}
day = {}
for p in sorted(glob.glob(DATA + r"\impressions\*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "timestamp", "item_id", "item_id__embedding_idx", "category_id"])
    fids = t.column("feed_id").to_numpy()
    ts = t.column("timestamp").to_numpy()
    ii = t.column("item_id").to_pylist()
    ee = t.column("item_id__embedding_idx").to_pylist()
    cc = t.column("category_id").to_pylist()
    for j, fid in enumerate(fids):
        day[int(fid)] = int((ts[j] + 3 * 3600) // 86400 - 20702)
        info[int(fid)] = (dict(zip(ii[j], ee[j])), dict(zip(ii[j], cc[j])))

NFEAT = 7
X = np.zeros((len(f), NFEAT))
for k, a in enumerate(start):
    b = a + ln[k]
    em, cm = info[int(f[a])]
    items = it[a:b]
    cats = np.array([cm[int(x)] for x in items])
    ei = np.array([em[int(x)] for x in items])
    V = E[np.maximum(ei, 0)].astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-6
    V[ei < 0] = 0
    C = V @ V.T
    sv = s[a:b]
    es = np.exp(sv - sv.max())
    same = cats[:, None] == cats[None, :]
    ncat = same.sum(1)
    ivc = np.log((same * es[None, :]).sum(1)) + sv.max()                 # IV of own category (incl. self)
    rel_c = np.log1p(((same * es[None, :]).sum(1) - es) / es)            # crowding relative to self, category
    out = [np.log(ncat), ivc, rel_c]
    for gm in (10.0, 30.0):
        W = np.exp(gm * (C - 1.0))
        np.fill_diagonal(W, 0.0)
        nb = (W * es[None, :]).sum(1)
        out.append(np.log(nb + 1e-12 * es.max()) + sv.max())             # soft neighbourhood IV (excl. self)
        out.append(np.log1p(nb / es))                                     # relative
    X[a:b] = np.column_stack(out)
print("features done", flush=True)
names = ["log_ncat", "IV_cat", "rel_cat", "N10", "rel10", "N30", "rel30"]


def wz(Z):
    mu = np.stack([np.bincount(g, Z[:, k]) / ln for k in range(Z.shape[1])], 1)
    return Z - mu[g]


Xw = wz(X)
fday = np.array([day[int(x)] for x in f[start]])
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
        ok = ys > 0
        loss = (lse[ok] - tl[ok] / ys[ok]).mean() + 1e-4 * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


sc = s[:, None]
sets = {"base": sc, "ctrl": np.column_stack([sc, Xw[:, [0]]]), "nest": np.column_stack([sc, Xw[:, [0, 1, 2]]]),
        "soft": np.column_stack([sc, Xw[:, [3, 4, 5, 6]]]), "all": np.column_stack([sc, Xw])}
res = {}
for nm, Z in sets.items():
    nd = np.zeros(nf)
    for k in (0, 1):
        trr = fold[g] != k
        ter = fold[g] == k
        w = fit(Z, trr) if nm != "base" else np.array([1.0])
        if k == 0 and nm != "base":
            print(f"  {nm} weights (fold 0): {np.round(w, 3)}")
        nd[fold == k] = ndcg_per_feed(f[ter], Z[ter] @ w, y[ter])[1]
    res[nm] = nd
    print(f"{nm}: NDCG {nd.mean():.5f}", flush=True)
for a_, b_ in (("ctrl", "base"), ("nest", "ctrl"), ("soft", "base"), ("all", "ctrl")):
    d = res[a_] - res[b_]
    msg = f"{a_} - {b_}: all {d.mean():+.5f} ± {d.std() / np.sqrt(nf):.5f}"
    for dd in (16, 18):
        mm = fday == dd
        msg += f"; d{dd} {d[mm].mean():+.5f} ± {d[mm].std() / np.sqrt(mm.sum()):.5f}"
    print(msg)
