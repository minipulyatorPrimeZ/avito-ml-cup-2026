# Кэш для судьи I: все ленты 32 OOF-файлов train (метки, pos, день, q) + скоры ближних сетей; val-скоры тех же сетей.
import glob, os, sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
R = Path(r"D:/avitoTech/competition/runs"); TR = Path(r"D:/avitoTech/competition/competition/train/impressions")
VA = Path(r"D:/avitoTech/competition/competition/val/impressions"); OUT = Path(r"D:/avitoTech/tmp/fable/cache")
nets = sorted(p.name for p in R.iterdir() if (p / "oof_train").is_dir() and len(list((p / "oof_train").glob("*.parquet"))) == 32)
print(len(nets), nets, flush=True)
files = sorted(os.listdir(R / nets[0] / "oof_train"))
t0 = time.time()
fid, iid, y, pos, day, ts, uid, ln_all, ffid = [], [], [], [], [], [], [], [], []
for fn in files:
    t = pq.read_table(TR / fn, columns=["feed_id", "timestamp", "user_id", "item_id", "target", "pos"])
    it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    f = t.column("feed_id").to_numpy(); fid.append(np.repeat(f, ln)); iid.append(it.flatten().to_numpy())
    y.append((t.column("target").combine_chunks().flatten().to_numpy() > 0).astype(np.int8))
    pos.append(t.column("pos").combine_chunks().flatten().to_numpy().astype(np.int16))
    tt = t.column("timestamp").to_numpy().astype(np.int64)
    ffid.append(f); ts.append(tt); uid.append(t.column("user_id").to_numpy()); ln_all.append(ln)
fid = np.concatenate(fid); iid = np.concatenate(iid); y = np.concatenate(y); pos = np.concatenate(pos)
ffid = np.concatenate(ffid); ts = np.concatenate(ts); uid = np.concatenate(uid); ln_all = np.concatenate(ln_all)
print("rows", len(fid), "feeds", len(ffid), time.time() - t0, flush=True)
z = np.load(r"D:/avitoTech/feats/rnd.npz"); o = np.argsort(z["feed_id"]); qq = z["q"][o][np.searchsorted(z["feed_id"][o], ffid)]
key = fid.astype(np.int64) * (1 << 32) + iid
o1 = np.argsort(key, kind="stable"); ks = key[o1]
dup = np.zeros(len(ks), bool); e = ks[1:] == ks[:-1]; dup[1:] |= e; dup[:-1] |= e
print("дублей (лента, товар):", dup.sum(), flush=True)
keep = o1[~dup]                      # строки train в порядке ключа, без дублей
fid, iid, y, pos = fid[keep], iid[keep], y[keep], pos[keep]; ks = ks[~dup]
S = np.zeros((len(nets), len(fid)), np.float32); P = np.zeros((len(nets), len(fid)), np.float32)
for k, r in enumerate(nets):
    a, b2, c, d = [], [], [], []
    for fn in files:
        t = pq.read_table(R / r / "oof_train" / fn)
        a.append(t.column("feed_id").to_numpy()); b2.append(t.column("item_id").to_numpy()); c.append(t.column("score").to_numpy())
        d.append(t.column("prod").to_numpy())
    kk = np.concatenate(a).astype(np.int64) * (1 << 32) + np.concatenate(b2)
    o2 = np.argsort(kk, kind="stable"); k2 = kk[o2]
    d2 = np.zeros(len(k2), bool); e = k2[1:] == k2[:-1]; d2[1:] |= e; d2[:-1] |= e
    o2 = o2[~d2]
    ok = np.array_equal(kk[o2], ks)
    print(r, "aligned", ok, flush=True)
    if not ok: raise SystemExit("ключи не совпали: " + r)
    S[k] = np.concatenate(c)[o2]; P[k] = np.concatenate(d)[o2]
np.savez(OUT / "i_oof.npz", nets=np.array(nets), fid=fid, iid=iid, y=y, pos=pos, ffid=ffid, ts=ts, uid=uid, ln=ln_all, q=qq, S=S, P=P)
# val
v0 = pq.read_table(R / nets[0] / "val_pred.parquet").to_pandas()
key = v0.feed_id.values.astype(np.int64) * (1 << 32) + v0.item_id.values
SV = np.zeros((len(nets), len(v0)), np.float32)
for k, r in enumerate(nets):
    v = pq.read_table(R / r / "val_pred.parquet").to_pandas()
    kk = v.feed_id.values.astype(np.int64) * (1 << 32) + v.item_id.values
    if not np.array_equal(kk, key): raise SystemExit("val порядок: " + r)
    SV[k] = v.score.values
vt = pq.read_table(str(VA), columns=["feed_id", "timestamp"]).to_pandas()
vday = ((vt.timestamp.values.astype(np.int64) + 3 * 3600) // 86400 - 20702)
np.savez(OUT / "i_val.npz", nets=np.array(nets), fid=v0.feed_id.values, iid=v0.item_id.values, y=v0.target.values.astype(np.int8), S=SV, dfid=vt.feed_id.values, dday=vday)
print("done", time.time() - t0)
