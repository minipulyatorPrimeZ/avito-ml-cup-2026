# d256 (дальние сети): val2 q>0.9, val2 q 0.5-0.9 с IPS^(1-q), дальний val; парно, кластер по пользователю
import numpy as np, pyarrow.parquet as pq, glob, sys
R = r"D:/avitoTech/competition/runs/"; C = r"D:/avitoTech/tmp/fable/cache/"
A = sys.argv[1].split(","); B = sys.argv[2].split(",")
b = np.load(C + "i_base.npz"); e = b["e"]; EDGES = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
z = np.load(r"D:/avitoTech/val2/meta.npz"); mq = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
fid, iid, pos = [], [], []
for f in sorted(glob.glob(r"D:/avitoTech/val2/train/impressions/*.parquet")):
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos"]); it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    fid.append(np.repeat(t.column("feed_id").to_numpy(), ln)); iid.append(it.flatten().to_numpy()); pos.append(t.column("pos").combine_chunks().flatten().to_numpy())
fid = np.concatenate(fid); iid = np.concatenate(iid); pos = np.concatenate(pos)
key = fid.astype(np.int64) * (1 << 32) + iid; ok = np.argsort(key); ks = key[ok]
def load(run, name):
    t = pq.read_table(R + run + "/" + name).to_pandas(); return t
def prep(name):
    t0 = load(A[0], name); o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o]
    k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n)
    def zb(runs):
        s = 0
        for r in runs:
            t = load(r, name); assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0), r
            x = t.score.values[o].astype(np.float64); m = np.bincount(g, x) / n; v = np.bincount(g, (x - m[g]) ** 2) / n; s = s + (x - m[g]) / (np.sqrt(v[g]) + 1e-9)
        od = np.lexsort((y, -s, g)); r_ = np.empty(len(od), np.int64); r_[od] = np.arange(len(od)) - st[g[od]]; return r_
    p = np.flatnonzero(y > 0); ra = zb(A)[p]; rb = zb(B)[p]
    return f, st, n, g, p, k0[o], 1 / np.log2(ra + 2.0) - 1 / np.log2(rb + 2.0)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(3000) + 2.0))]
print("A =", A, "B =", B)
f, st, n, g, p, k, dd = prep("val_pred.parquet"); F = len(n); npos = np.bincount(g[p], minlength=F); d = np.bincount(g[p], dd, F) / cum[npos]
print(f"дальний val: {d.mean():+.5f} ± {d.std() / np.sqrt(F):.5f}")
f, st, n, g, p, k, dd = prep("val2_pred.parquet"); F = len(n); npos = np.bincount(g[p], minlength=F); idcg = cum[npos]
q = np.array([mq[x] for x in f[st].tolist()])
ix = np.searchsorted(ks, k[p]); assert np.array_equal(ks[ix], k[p]); pp = pos[ok][ix].astype(int)
d = np.bincount(g[p], dd, F) / idcg; m = q > 0.9
print(f"val2 q>0.9 (лент {m.sum()}): {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f}")
w = 1 / e[np.searchsorted(EDGES, pp, side='right') - 1] ** (1 - q[g[p]])
num = np.bincount(g[p], w * dd, F) / idcg; den = np.bincount(g[p], w, F) / np.maximum(npos, 1)
for nm, mm in (("q 0.5–0.9, IPS^(1−q)", ~m), ("все 60 тыс., IPS^(1−q)", np.ones(F, bool))):
    est = num[mm].sum() / den[mm].sum(); r = (num - est * den)[mm]
    print(f"val2 {nm} (лент {mm.sum()}): {est:+.5f} ± {np.sqrt((r ** 2).sum()) / den[mm].sum():.5f}")
print(f"val2 q 0.5–0.9 без поправки: {d[~m].mean():+.5f} ± {d[~m].std() / np.sqrt((~m).sum()):.5f}")
