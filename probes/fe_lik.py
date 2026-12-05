"""04.12 H28 mechanism check (CPU): does the session-end term c(fe) in the training likelihood of ordered train feeds
improve the relevance score on random-order val?  Small MLP on the stack feature table (feats/train: 32 files, feats/val).
Variants: none (no position term), pal (b(pos)), palfe (b(pos) + c(fe, random-feed flag)); rel only at eval.
usage: python fe_lik.py --variants none,pal,palfe --seeds 1,2 --epochs 3"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="none,pal,palfe")
ap.add_argument("--seeds", default="1,2")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--files", type=int, default=32)
ap.add_argument("--fe-max", type=int, default=20)
ap.add_argument("--threads", type=int, default=6)
args = ap.parse_args()
torch.set_num_threads(args.threads)
T0 = time.time()
DROP = {"pop_cand", "pop_hist", "pop_cand_rk", "feed_id", "item_id", "user_id", "target", "pos", "category_id"}


def log(s):
    print(f"[{time.time() - T0:7.0f}s] {s}", flush=True)


def load(paths, with_pos):
    cols = None
    Xs, F, Y, P = [], [], [], []
    for p in paths:
        t = pq.read_table(p)
        if cols is None:
            cols = [c for c in t.schema.names if c not in DROP]
        Xs.append(np.stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in cols], 1))
        F.append(t.column("feed_id").to_numpy().astype(np.int64))
        Y.append(t.column("target").to_numpy().astype(np.float32))
        P.append(t.column("pos").to_numpy().astype(np.int64) if with_pos else np.zeros(t.num_rows, np.int64))
    X, F, Y, P = np.concatenate(Xs), np.concatenate(F), np.concatenate(Y), np.concatenate(P)
    o = np.lexsort((P, F))
    return cols, np.nan_to_num(X[o]), F[o], Y[o], P[o]


tr_paths = sorted(glob.glob(r"D:\avitoTech\feats\train\*.parquet"))[: args.files]
va_paths = sorted(glob.glob(r"D:\avitoTech\feats\val\*.parquet"))
cols, X, F, Y, P = load(tr_paths, True)
_, Xv, Fv, Yv, _ = load(va_paths, False)
mu, sd = X.mean(0), X.std(0) + 1e-6
X = (X - mu) / sd
Xv = (Xv - mu) / sd
log(f"train rows {len(X)}, feats {len(cols)}; val rows {len(Xv)}")

# feed segments; fe = position from end by rank of pos inside the logged feed; random-feed flag from rnd.npz (q > 0.5)
start = np.r_[0, np.flatnonzero(F[1:] != F[:-1]) + 1]
ln = np.diff(np.r_[start, len(F)])
gid = np.repeat(np.arange(len(start)), ln)
rk = np.arange(len(F)) - start[gid]
fe = np.minimum(ln[gid] - 1 - rk, args.fe_max)
z = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
rnd_feed = np.array([qmap.get(int(f), 0.0) > 0.5 for f in F[start]])
rnd = rnd_feed[gid].astype(np.int64)
P = np.clip(P, 0, 300)
keep_feed = np.bincount(gid, Y) > 0
log(f"feeds {len(start)}, random {rnd_feed.mean():.3f}, with click {keep_feed.mean():.3f}; "
    f"CTR fe=0 rnd {Y[(fe == 0) & (rnd == 1)].mean():.3f} rank {Y[(fe == 0) & (rnd == 0)].mean():.3f}, "
    f"fe=2 rnd {Y[(fe == 2) & (rnd == 1)].mean():.3f} rank {Y[(fe == 2) & (rnd == 0)].mean():.3f}, all {Y.mean():.4f}")

# val day per feed
vday = {}
for p in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "timestamp"])
    for f, ts in zip(t.column("feed_id").to_numpy(), t.column("timestamp").to_numpy()):
        vday[int(f)] = int((ts + 3 * 3600) // 86400 - 20702)

Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
Pt, FEt, Rt = torch.from_numpy(P), torch.from_numpy(fe.astype(np.int64)), torch.from_numpy(rnd)
feeds_ok = np.flatnonzero(keep_feed)


class Net(torch.nn.Module):
    def __init__(self, nf, variant):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(nf, 192), torch.nn.ReLU(), torch.nn.Linear(192, 192), torch.nn.ReLU(),
                                       torch.nn.Linear(192, 1))
        self.variant = variant
        self.pb = torch.nn.Embedding(301, 1)
        self.fb = torch.nn.Embedding(2 * (args.fe_max + 1), 1)
        torch.nn.init.zeros_(self.pb.weight)
        torch.nn.init.zeros_(self.fb.weight)

    def forward(self, x, pos=None, fe=None, rnd=None):
        s = self.mlp(x).squeeze(-1)
        if pos is None or self.variant == "none":
            return s
        s = s + self.pb(pos).squeeze(-1)
        if self.variant == "palfe":
            s = s + self.fb(fe + rnd * (args.fe_max + 1)).squeeze(-1)
        return s


def seg_ce(logit, y, seg, nseg):
    m = torch.full((nseg,), -1e9).scatter_reduce(0, seg, logit.detach(), reduce="amax")
    e = torch.exp(logit - m[seg])
    lse = torch.log(torch.zeros(nseg).index_add(0, seg, e)) + m
    ys = torch.zeros(nseg).index_add(0, seg, y)
    tl = torch.zeros(nseg).index_add(0, seg, y * logit) / ys
    return (lse - tl).mean()


def run(variant, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(X.shape[1], variant)
    bias_p = list(net.pb.parameters()) + list(net.fb.parameters())
    opt = torch.optim.AdamW([{"params": net.mlp.parameters(), "lr": 2e-3, "weight_decay": 1e-4},
                             {"params": bias_p, "lr": 3e-2, "weight_decay": 0.0}])
    BF = 400
    nsteps = args.epochs * (len(feeds_ok) // BF)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-3, 3e-2], total_steps=nsteps, pct_start=0.05)
    step = 0
    for ep in range(args.epochs):
        perm = rng.permutation(feeds_ok)
        tot = 0.0
        for b in range(len(perm) // BF):
            fb = perm[b * BF:(b + 1) * BF]
            st, l = start[fb], ln[fb]
            rows = np.repeat(st - np.r_[0, np.cumsum(l)[:-1]], l) + np.arange(l.sum())
            seg = torch.from_numpy(np.repeat(np.arange(len(fb)), l))
            ri = torch.from_numpy(rows)
            logit = net(Xt[ri], Pt[ri], FEt[ri], Rt[ri])
            loss = seg_ce(logit, Yt[ri], seg, len(fb))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot += loss.item()
        log(f"{variant} s{seed} ep{ep + 1} loss {tot / (len(perm) // BF):.4f}")
    with torch.no_grad():
        sv = torch.cat([net(torch.from_numpy(Xv[i:i + 500000])) for i in range(0, len(Xv), 500000)]).numpy()
    f, nd = ndcg_per_feed(Fv, sv, Yv)
    out = {"f": f, "nd": nd}
    if variant != "none":
        out["pb"] = net.pb.weight.detach().numpy().ravel()[[0, 5, 10, 30, 60, 120, 200]]
        out["fb"] = net.fb.weight.detach().numpy().ravel()
    log(f"{variant} s{seed}: val NDCG {nd.mean():.5f}")
    return out


res = {}
for v in args.variants.split(","):
    for s in [int(x) for x in args.seeds.split(",")]:
        res[(v, s)] = run(v, s)
days = np.array([vday.get(int(x), -1) for x in res[next(iter(res))]["f"]])
for v in args.variants.split(","):
    for s in [int(x) for x in args.seeds.split(",")]:
        r = res[(v, s)]
        if "fb" in r:
            k = args.fe_max + 1
            log(f"{v} s{s} pb[0,5,10,30,60,120,200] {np.round(r['pb'], 2)}; fe ranker {np.round(r['fb'][:6], 2)} random {np.round(r['fb'][k:k + 6], 2)}")
vs = args.variants.split(",")
seeds = [int(x) for x in args.seeds.split(",")]
for a in vs:
    for b in vs:
        if a >= b:
            continue
        d = np.mean([res[(b, s)]["nd"] - res[(a, s)]["nd"] for s in seeds], 0)
        msg = f"{b} - {a} (mean of seeds): all {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}"
        for dd in (16, 18):
            m = days == dd
            msg += f"; d{dd} {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f}"
        log(msg)
