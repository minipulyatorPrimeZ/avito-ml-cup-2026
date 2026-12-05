"""E1: профиль признаков будущего по потокам и окнам: покрытие, n, dt1, доля нулевого Δf5, CTR."""
import sys, glob, os
import numpy as np, pyarrow.parquet as pq
W = np.array([2., 6, 24, 48, 96])
def day_of(ts): return (ts + 3*3600)//86400 - 20702
def load(files, ldir, need_t=True, feedsel=None):
    out = []
    for f in files:
        cols = ["feed_id", "timestamp", "item_id", "f5"] + (["target"] if need_t else [])
        t = pq.read_table(f, columns=cols)
        it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
        ts = np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)
        fid = np.repeat(t.column("feed_id").to_numpy(), ln)
        y = t.column("target").combine_chunks().flatten().to_numpy().astype(np.int8) if need_t else np.zeros(len(ts), np.int8)
        z = np.load(os.path.join(ldir, os.path.basename(f) + ".npz"))
        nr = len(ts); assert int(z["nrows"][0]) == nr
        dt1 = np.full(nr, np.inf, np.float32); dt1[z["idx"]] = z["dt1"]
        d51 = np.zeros(nr, np.float32); d51[z["idx"]] = z["d51"]
        n = np.zeros((nr, 5), np.float32); n[z["idx"]] = z["n"]
        d5l = np.zeros((nr, 5), np.float32); d5l[z["idx"]] = z["d5l"]
        out.append((fid, ts, y, dt1, d51, n, d5l))
    return [np.concatenate(x) for x in zip(*out)]
def prof(name, fid, ts, y, dt1, d51, n, d5l, end_day, keep=None, lab=True):
    d = day_of(ts)
    av = ((end_day + 20702 + 1)*86400 - 3*3600 - ts)/3600.0
    if keep is not None:
        ts, y, dt1, d51, n, d5l, d, av = [a[keep] for a in (ts, y, dt1, d51, n, d5l, d, av)]
    jc = np.searchsorted(W, np.minimum(av, 96), side="right") - 1
    print(f"\n== {name}: строк {len(ts):,}, CTR {y.mean():.4f}")
    for dd in np.unique(d):
        for j in np.unique(jc[d == dd]):
            m = (d == dd) & (jc == j)
            if m.sum() < 20000 or j < 0: continue
            nn = n[m, j]; has = nn > 0; yy = y[m]
            ex = dt1[m] <= av[m]            # показ в точном доступном окне
            z0 = has & (np.abs(d51[m]) < 1e-6); up = has & (d51[m] > 1e-6); dn = has & (d51[m] < -1e-6)
            s = (f"д{dd} окно {int(W[j]):2d}ч строк {m.sum():8,} | has {has.mean():.3f} (точное окно {ex.mean():.3f}) n|has {nn[has].mean():.2f} "
                 f"dt1 мед {np.median(dt1[m][has]):.1f}ч | Δ=0 {z0.sum()/max(has.sum(),1):.3f} Δ>0 {up.sum()/max(has.sum(),1):.3f}")
            if lab:
                c0 = yy[~has].mean()
                s += (f" | CTR нет {c0:.4f} has ×{yy[has].mean()/c0:.2f} Δ=0 ×{yy[z0].mean()/c0:.2f} Δ>0 ×{yy[up].mean()/c0:.2f} Δ<0 ×{yy[dn].mean()/c0:.2f}")
            print(s, flush=True)
C = r"D:\avitoTech\competition\competition"
v2f = sorted(glob.glob(r"D:\avitoTech\val2\train\impressions\*.parquet"))
m = np.load(r"D:\avitoTech\val2\meta.npz"); q9 = set(m["feed_id"][m["q"] > 0.9].tolist())
for sub in ("lead", "lead_rnd"):
    a = load(v2f, rf"D:\avitoTech\val2\{sub}\train")
    keep = np.isin(a[0], np.fromiter(q9, np.int64))
    prof(f"val2 q>0.9, поток {sub}", *a, end_day=13, keep=keep)
tf = sorted(glob.glob(C + r"\test\impressions\*.parquet"))
a = load(tf, r"D:\avitoTech\feats\lead\test", need_t=False)
prof("test", *a, end_day=23, lab=False)
vf = sorted(glob.glob(C + r"\val\impressions\*.parquet"))
a = load(vf, r"D:\avitoTech\feats\lead\val")
prof("val, свой день", *a, end_day=day_of(a[1]))
prof("val, полное (96ч, с пропусками)", *a, end_day=day_of(a[1]) + 1000)
# train: 6 файлов, оба потока, окно как при обучении (все строки; и отдельно случайные ленты)
trf = sorted(glob.glob(C + r"\train\impressions\*.parquet"))[5:500:90]
z = np.load(r"D:\avitoTech\feats\rnd.npz"); r9 = z["feed_id"][z["q"] > 0.9]
for sub in ("lead", "lead_rnd"):
    a = load(trf, rf"D:\avitoTech\feats\{sub}\train")
    d = day_of(a[1]); kd = d <= 5
    prof(f"train дни 0–5 (окно 96 доступно), все ленты, поток {sub}", *a, end_day=np.where(d <= 8, 8 + 0*d, 13), keep=kd)
    prof(f"train дни 0–5, случайные q>0.9, поток {sub}", *a, end_day=np.where(d <= 8, 8 + 0*d, 13), keep=kd & np.isin(a[0], r9))
