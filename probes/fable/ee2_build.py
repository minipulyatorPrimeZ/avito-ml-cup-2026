"""E2: кэш для val2 q>0.9: будущие (до 8) и прошлые (до 3) показы товара в потоке случайных лент train дней 11–13 (чётные файлы, q>0.9) — как val2\lead_rnd."""
import sys, time, glob
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
T0 = time.time()
D = r"D:\avitoTech\competition\competition"
z = np.load(r"D:\avitoTech\feats\rnd.npz")
r9 = np.sort(z["feed_id"][z["q"] > 0.9].astype(np.int64))
def isin(x, s):
    j = np.minimum(np.searchsorted(s, x), len(s) - 1); return s[j] == x
tr = parts(D, "train")
ts_, it_, f5_ = [], [], []
for i, f in enumerate(tr):
    if i % 2: continue
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "f5"])
    tsf = t.column("timestamp").to_numpy().astype(np.int64)
    d = (tsf + 3*3600)//86400 - 20702
    keep = isin(t.column("feed_id").to_numpy().astype(np.int64), r9) & (d >= 11) & (d <= 13)
    iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy()); rk = np.repeat(keep, ln)
    ts_.append(np.repeat(tsf, ln)[rk]); it_.append(iv.flatten().to_numpy().astype(np.int64)[rk])
    f5_.append(t.column("f5").combine_chunks().flatten().to_numpy().astype(np.float32)[rk])
    if i % 40 == 0: print(f"[{time.time()-T0:5.0f}s] файл {i}", flush=True)
ts, it, f5 = map(np.concatenate, (ts_, it_, f5_))
key = (it << 32) + ts; o = np.argsort(key, kind="stable"); key, sts, sf5, sit = key[o], ts[o], f5[o], it[o]
N = len(key); print(f"поток: {N:,} показов", flush=True)
m = np.load(r"D:\avitoTech\val2\meta.npz"); q9 = np.sort(m["feed_id"][m["q"] > 0.9].astype(np.int64))
K, P = 8, 3
R = {k: [] for k in ["fid", "ts", "y", "item", "f5", "f4", "f1", "FD", "FV", "PD", "PV", "tot"]}
for f in sorted(glob.glob(r"D:\avitoTech\val2\train\impressions\*.parquet")):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "f5", "f4", "f1", "target"])
    iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy())
    keep = np.repeat(isin(t.column("feed_id").to_numpy().astype(np.int64), q9), ln)
    g = lambda c: t.column(c).combine_chunks().flatten().to_numpy()[keep]
    rts = np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)[keep]
    rit = iv.flatten().to_numpy().astype(np.int64)[keep]; rf5 = g("f5").astype(np.float32)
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
    for k, v in dict(fid=np.repeat(t.column("feed_id").to_numpy().astype(np.int64), ln)[keep], ts=rts, y=g("target").astype(np.int8), item=rit, f5=rf5,
                     f4=g("f4").astype(np.float32), f1=g("f1").astype(np.float32), FD=FD, FV=FV, PD=PD, PV=PV, tot=tot.astype(np.int32)).items():
        R[k].append(v)
R = {k: np.concatenate(v) for k, v in R.items()}
np.savez(r"D:\avitoTech\tmp\fable\cache\ee2_val2.npz", **R)
print(f"[{time.time()-T0:5.0f}s] строк {len(R['y']):,}; с будущим 96ч {(R['FD'][:,0]<1e9).mean():.3f}; 2+ показа {(R['FD'][:,1]<1e9).mean():.3f}; 8 показов {(R['FD'][:,7]<1e9).mean():.4f}; с прошлым {(R['PD'][:,0]<1e9).mean():.3f}")
