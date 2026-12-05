"""E5: кэш для val: будущие (до 8) и прошлые (до 3) показы товара в потоке val ∪ test (как feats\lead\val)."""
import sys, time, glob
import numpy as np, pyarrow.parquet as pq
D = r"D:\avitoTech\competition\competition"
vf = sorted(glob.glob(D + r"\val\impressions\*.parquet")); tf = sorted(glob.glob(D + r"\test\impressions\*.parquet"))
ts_, it_, f5_ = [], [], []
for f in vf + tf:
    t = pq.read_table(f, columns=["timestamp", "item_id", "f5"])
    iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy())
    ts_.append(np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)); it_.append(iv.flatten().to_numpy().astype(np.int64))
    f5_.append(t.column("f5").combine_chunks().flatten().to_numpy().astype(np.float32))
ts, it, f5 = map(np.concatenate, (ts_, it_, f5_))
key = (it << 32) + ts; o = np.argsort(key, kind="stable"); key, sts, sf5, sit = key[o], ts[o], f5[o], it[o]; N = len(key)
K, P = 8, 3
R = {k: [] for k in ["fid", "ts", "y", "item", "f5", "f4", "f1", "FD", "FV", "PD", "PV", "tot"]}
for f in vf:
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "f5", "f4", "f1", "target"])
    iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy())
    g = lambda c: t.column(c).combine_chunks().flatten().to_numpy()
    rts = np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln); rit = iv.flatten().to_numpy().astype(np.int64); rf5 = g("f5").astype(np.float32)
    base = (rit << 32) + rts
    lo = np.searchsorted(key, base, side="right"); lp = np.searchsorted(key, base, side="left") - 1
    FD = np.full((len(rts), K), np.inf, np.float32); FV = np.zeros((len(rts), K), np.float32)
    for k in range(K):
        j = np.minimum(lo + k, N - 1); ok = (lo + k < N) & (sit[j] == rit) & (sts[j] - rts <= 96*3600)
        FD[ok, k] = (sts[j][ok] - rts[ok])/3600.0; FV[ok, k] = sf5[j][ok] - rf5[ok]
    PD = np.full((len(rts), P), np.inf, np.float32); PV = np.zeros((len(rts), P), np.float32)
    for k in range(P):
        j = np.maximum(lp - k, 0); ok = (lp - k >= 0) & (sit[j] == rit)
        PD[ok, k] = (rts[ok] - sts[j][ok])/3600.0; PV[ok, k] = rf5[ok] - sf5[j][ok]
    tot = np.searchsorted(key, (rit + 1) << 32) - np.searchsorted(key, rit << 32)
    for k, v in dict(fid=np.repeat(t.column("feed_id").to_numpy().astype(np.int64), ln), ts=rts, y=g("target").astype(np.int8), item=rit, f5=rf5,
                     f4=g("f4").astype(np.float32), f1=g("f1").astype(np.float32), FD=FD, FV=FV, PD=PD, PV=PV, tot=tot.astype(np.int32)).items():
        R[k].append(v)
R = {k: np.concatenate(v) for k, v in R.items()}
np.savez(r"D:\avitoTech\tmp\fable\cache\ee5_val.npz", **R)
print(f"строк {len(R['y']):,}; с будущим 96ч {(R['FD'][:,0]<1e9).mean():.3f}; с прошлым {(R['PD'][:,0]<1e9).mean():.3f}")
