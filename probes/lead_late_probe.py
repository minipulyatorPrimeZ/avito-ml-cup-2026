"""22.11 спринт: «поздние» будущие показы (первый будущий показ через 48–96 ч) — сеть их не видит.
При оценке окно = min(доступно, 96 - 1e-3) квантуется вниз по LEAD_W = [2, 6, 24, 48, 96] -> у лент паблика (62–96 ч будущего) окно 48 ч;
товар, чей следующий показ позже 48 ч, выглядит как «показов нет». В feats\\lead_rnd хранится n[96] (обрезано концом данных) и dt1, d51.
A) test: доля строк паблика / привата с первым будущим показом только после 48 ч.
B) OOF train (32 файла, случайные ленты дней 0–4, будущего >= 96 ч): CTR групп, сигнал d51, post-hoc условный логит поверх ансамбля OOF."""
import os
import sys
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
LR = r"D:\avitoTech\feats\lead_rnd"
RUNS = r"D:\avitoTech\competition\runs"
MEM = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e16_s64", "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56"]


def day(ts):
    return (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702


def lead_rows(sp, f, nrows):
    z = np.load(os.path.join(LR, sp, os.path.basename(f) + ".npz"))
    assert int(z["nrows"][0]) == nrows
    n = np.zeros((nrows, 5), np.int64)
    dt1 = np.full(nrows, np.nan, np.float32)
    d51 = np.zeros(nrows, np.float32)
    n[z["idx"]] = z["n"]
    dt1[z["idx"]] = z["dt1"].astype(np.float32)
    d51[z["idx"]] = z["d51"].astype(np.float32)
    return n, dt1, d51


# ---------- A) test ----------
print("=== A) test ===", flush=True)
te = parts(D, "test")
fts = []
for f in te:
    t = pq.read_table(f, columns=["timestamp"])
    fts.append(t.column("timestamp").to_numpy().astype(np.int64))
thr = np.quantile(np.concatenate(fts), 0.30)
acc = {k: np.zeros(4) for k in ("pub", "priv")}
avs = {"pub": [], "priv": []}
end = (23 + 20702 + 1) * 86400 - 3 * 3600
for f in te:
    t = pq.read_table(f, columns=["timestamp", "item_id"])
    ln = np.diff(t.column("item_id").combine_chunks().offsets.to_numpy())
    ts = np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)
    n, dt1, d51 = lead_rows("test", f, len(ts))
    pub = ts < thr
    for k, m in (("pub", pub), ("priv", ~pub)):
        acc[k] += [m.sum(), (m & (n[:, 3] > 0)).sum(), (m & (n[:, 3] == 0) & (n[:, 4] > 0)).sum(), (m & (n[:, 4] == 0)).sum()]
        avs[k].append((end - ts[m]) / 3600.0)
for k in ("pub", "priv"):
    a = acc[k]
    av = np.concatenate(avs[k])
    print(f"{k}: строк {int(a[0]):,}; показ в 48 ч {a[1] / a[0]:.3f}; только после 48 ч {a[2] / a[0]:.4f}; нет за 96 ч {a[3] / a[0]:.3f}; "
          f"доступно будущего, ч: мин {av.min():.0f} медиана {np.median(av):.0f} макс {av.max():.0f}", flush=True)

# ---------- B) OOF train ----------
print("=== B) OOF train: случайные ленты дней 0–4 ===", flush=True)
z = np.load(r"D:\avitoTech\feats\rnd.npz")
qmap = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
tr = parts(D, "train")
oof_files = sorted(os.listdir(os.path.join(RUNS, MEM[0], "oof_train")))
mem = [m for m in MEM if all(os.path.exists(os.path.join(RUNS, m, "oof_train", x)) for x in oof_files)]
print("члены с OOF:", mem, flush=True)
FID, Y, S, G, DD, NN = [], [], [], [], [], []
for x in oof_files:
    f = [p for p in tr if os.path.basename(p) == x][0]
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "target"])
    it = t.column("item_id").combine_chunks()
    ln = np.diff(it.offsets.to_numpy())
    fid = np.repeat(t.column("feed_id").to_numpy().astype(np.int64), ln)
    ts = np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)
    iid = it.flatten().to_numpy().astype(np.int64)
    y = t.column("target").combine_chunks().flatten().to_numpy().astype(np.float32)
    n, dt1, d51 = lead_rows("train", f, len(ts))
    q = np.array([qmap.get(int(v), 0.0) for v in t.column("feed_id").to_numpy()])
    keep = np.repeat(q > 0.9, ln) & (day(ts) <= 4)
    key = (fid << 32) + iid
    zs = np.zeros(len(ts))
    for m in mem:
        o = pq.read_table(os.path.join(RUNS, m, "oof_train", x), columns=["feed_id", "item_id", "score"])
        ok = (o.column("feed_id").to_numpy().astype(np.int64) << 32) + o.column("item_id").to_numpy().astype(np.int64)
        sc = o.column("score").to_numpy().astype(np.float64)
        srt = np.argsort(ok)
        pos = np.searchsorted(ok[srt], key)
        pos = np.minimum(pos, len(ok) - 1)
        hit = ok[srt][pos] == key
        assert hit[keep].all(), m
        s = sc[srt][pos]
        # z-score в ленте
        _, inv = np.unique(fid, return_inverse=True)
        cnt = np.bincount(inv)
        mu = np.bincount(inv, s) / cnt
        sd = np.sqrt(np.maximum(np.bincount(inv, s * s) / cnt - mu ** 2, 1e-12))
        zs += (s - mu[inv]) / sd[inv]
    g = np.where(n[:, 3] > 0, 1, np.where(n[:, 4] > 0, 2, 0))
    FID.append(fid[keep]), Y.append(y[keep]), S.append(zs[keep] / len(mem)), G.append(g[keep]), DD.append(d51[keep]), NN.append(n[keep, 4])
fid, y, s, g, d51, n96 = (np.concatenate(v) for v in (FID, Y, S, G, DD, NN))
nf = len(np.unique(fid))
print(f"строк {len(y):,}, лент {nf:,}, позитивов {int(y.sum()):,}", flush=True)
for k, name in ((0, "нет показа за 96 ч"), (1, "показ в 48 ч (сеть видит)"), (2, "первый показ 48–96 ч (сеть не видит)")):
    m = g == k
    print(f"  {name}: доля строк {m.mean():.3f}, CTR {y[m].mean():.4f}, доля позитивов {y[m].sum() / y.sum():.3f}", flush=True)


def auc(a, b):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b]))
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


for k in (1, 2):
    m = g == k
    print(f"  AUC d51 (клик против нет) в группе {k}: {auc(d51[m & (y > 0)], d51[m & (y == 0)]):.3f}", flush=True)

# post-hoc: условный логит поверх ансамбля, признаки только группы 2 (то, что сеть не видит) — 2 половины по лентам
late = (g == 2).astype(np.float64)
X = np.stack([late, late * 10 * d51, late * np.log1p(n96), late * (10 * d51 > 0.05)], 1)
_, inv = np.unique(fid, return_inverse=True)
half = np.array([zlib.crc32(int(v).to_bytes(8, "little", signed=True)) % 2 for v in np.unique(fid)])[inv]


def nll(w, m):
    sc = s[m] * w[0] + X[m] @ w[1:]
    iv = inv[m]
    mx = np.zeros(inv.max() + 1) - 1e9
    np.maximum.at(mx, iv, sc)
    e = np.exp(sc - mx[iv])
    lse = np.log(np.bincount(iv, e, minlength=len(mx))) + mx
    yy = y[m]
    npos = np.bincount(iv, yy, minlength=len(mx))
    return -(yy * sc).sum() + (npos * np.where(npos > 0, lse, 0)).sum()


base_f, base = ndcg_per_feed(fid, s, y)
tot = []
for h in (0, 1):
    w = minimize(nll, np.r_[1.0, np.zeros(X.shape[1])], args=(half == h,), method="L-BFGS-B").x
    m = half != h
    sc = s * w[0] + X @ w[1:]
    ff, r1 = ndcg_per_feed(fid[m], sc[m], y[m])
    _, r0 = ndcg_per_feed(fid[m], s[m], y[m])
    d = r1 - r0
    tot.append(d)
    print(f"  половина {1 - h}: веса {np.round(w, 3)}, NDCG {r0.mean():.5f} -> {r1.mean():.5f}, разница {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}", flush=True)
d = np.concatenate(tot)
print(f"post-hoc поздних показов поверх ансамбля OOF: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (лент {len(d):,})", flush=True)
