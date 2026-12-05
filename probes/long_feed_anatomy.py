"""04.12: anatomy of losses by feed length on val (eq_kd7 pool).
For each length bucket: NDCG; positive's rank overall / within its category; share of feed in the positive's category;
number of categories; oracle 'category on top' (rank positive's category block first, keep order inside) and oracle
'perfect within category' (positive first inside its category, categories by model) — where the loss sits."""
import glob
import sys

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
    s += load(r)[3]
s /= len(RUNS)
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
ln = np.diff(np.r_[start, len(f)])
nf = len(start)
catmap = {}
for p in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(p, columns=["feed_id", "item_id", "category_id"])
    for fid, ii, cc in zip(t.column("feed_id").to_numpy(), t.column("item_id").to_pylist(), t.column("category_id").to_pylist()):
        catmap[int(fid)] = dict(zip(ii, cc))
cat = np.empty(len(f), np.int64)
for k, a in enumerate(start):
    cm = catmap[int(f[a])]
    cat[a:a + ln[k]] = [cm[int(x)] for x in it[a:a + ln[k]]]

base = ndcg_per_feed(f, s, y)[1]
s_cat = s.copy()      # oracle: positive categories' blocks on top (keep model order inside)
s_in = s.copy()       # oracle: inside each positive's category, positives first; categories as model
rank_all, rank_in, share, ncats, cold = [], [], [], [], []
for k, a in enumerate(start):
    b = a + ln[k]
    sv, yv, cv = s[a:b], y[a:b], cat[a:b]
    pc = np.unique(cv[yv > 0])
    inpc = np.isin(cv, pc)
    s_cat[a:b] = sv + 1e3 * inpc
    # within positive categories: lift positives just above the best item of their category
    for c in pc:
        m = cv == c
        top = sv[m].max()
        idx = np.flatnonzero(m & (yv > 0))
        s_in[a + idx] = top + 1e-3 * (1 + np.arange(len(idx)))
    order = np.argsort(-sv)
    rk = np.empty(len(sv))
    rk[order] = np.arange(1, len(sv) + 1)
    j = np.flatnonzero(yv > 0)[0]
    rank_all.append(rk[j])
    m = cv == cv[j]
    rank_in.append(1 + (sv[m] > sv[j]).sum())
    share.append(m.mean())
    ncats.append(len(np.unique(cv)))
nd_cat = ndcg_per_feed(f, s_cat, y)[1]
nd_in = ndcg_per_feed(f, s_in, y)[1]
rank_all, rank_in, share, ncats = map(np.array, (rank_all, rank_in, share, ncats))
edges = [0, 30, 60, 100, 150, 1000]
print("M bucket | feeds | NDCG | oracle cat-on-top | oracle in-cat | med rank | med rank in cat | med share of pos cat | med #cats")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ln >= lo) & (ln < hi)
    print(f"[{lo},{hi}) | {m.sum()} | {base[m].mean():.4f} | {nd_cat[m].mean():.4f} | {nd_in[m].mean():.4f} | {np.median(rank_all[m]):.0f}"
          f" | {np.median(rank_in[m]):.0f} | {np.median(share[m]):.2f} | {np.median(ncats[m]):.0f}")
print(f"all | {nf} | {base.mean():.4f} | {nd_cat.mean():.4f} | {nd_in.mean():.4f}")
# loss decomposition: share of (1 - NDCG) removed by each oracle, by bucket
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ln >= lo) & (ln < hi)
    L = 1 - base[m].mean()
    print(f"[{lo},{hi}): loss {L:.4f}; removed by cat-on-top {(nd_cat[m].mean() - base[m].mean()) / L:.2f}, by in-cat {(nd_in[m].mean() - base[m].mean()) / L:.2f}")
