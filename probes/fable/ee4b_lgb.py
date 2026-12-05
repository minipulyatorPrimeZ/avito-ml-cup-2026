"""E4: LGB-остаток поверх дальних сетей на val2 q>0.9 (поток случайных лент), CV по лентам. Варианты признаков будущего и окна.
  python ee4_lgb.py <base: imlp|leadr> <scen: N|S29|S28> <variants: Q,X,R,...>"""
import sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
T0 = time.time()
base, scen, variants = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
VAL = len(sys.argv) > 4
C = np.load("D:/avitoTech/tmp/fable/cache/ee5_val.npz" if VAL else "D:/avitoTech/tmp/fable/cache/ee2_val2.npz")
fid, ts, y, item = C["fid"], C["ts"], C["y"], C["item"]
o = np.lexsort((item, fid)); 
R = r"D:\avitoTech\competition\runs" + "\\"
runs = {"imlp": [("far_imlp", "val2_pred.parquet"), ("far_imlp_s22", "val2_pred.parquet"), ("far_imlp_s23", "val2_pred.parquet")],
        "leadr": [("far_leadr", "val2_pred_rnd.parquet"), ("far_leadr_s22", "val2_pred_rnd.parquet")]}[base]
if VAL: runs = [(r, "val_pred.parquet") for r, _ in runs]
zs = 0
keyc = fid[o] * (1 << 32) + item[o]
for r, fn in runs:
    t = pq.read_table(R + r + "\\" + fn, columns=["feed_id", "item_id", "score"]).to_pandas()
    g = t.groupby("feed_id").score; t["z"] = (t.score - g.transform("mean"))/(g.transform("std") + 1e-9)
    kp = t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values.astype(np.int64)
    op = np.argsort(kp); j = np.searchsorted(kp[op], keyc); assert (kp[op][j] == keyc).all()
    zz = np.empty(len(fid), np.float32); zz[o] = t.z.values[op][j]; zs = zs + zz
zs = zs/len(runs)
day = (ts + 3*3600)//86400 - 20702
endd = {"N": (day + 1000) if VAL else np.full_like(day, 13), "S29": day, "S28": day + 1}[scen]
sel = np.ones(len(day), bool) if scen != "S28" else day <= 12
h = np.minimum(((endd + 20702 + 1)*86400 - 3*3600 - ts)/3600.0, 96.0).astype(np.float32)
FD, FV, PD, PV = C["FD"], C["FV"], C["PD"], C["PV"]
# логистическая калибровка базы
a, b = 1.0, np.log(y.mean()/(1 - y.mean()))
for _ in range(30):
    p = 1/(1 + np.exp(-(a*zs + b))); g0 = (p - y).sum(); g1 = ((p - y)*zs).sum(); w = p*(1 - p)
    H = np.array([[w.sum(), (w*zs).sum()], [(w*zs).sum(), (w*zs*zs).sum()]]); d = np.linalg.solve(H, [g0, g1]); b -= d[0]; a -= d[1]
init = (a*zs + b).astype(np.float64)
print(f"база {base}: a={a:.3f}; сценарий {scen}: строк {sel.sum():,}", flush=True)
ufid, finv = np.unique(fid, return_inverse=True)
def zfeed(x, m):
    cnt = np.bincount(finv, minlength=len(ufid)).astype(np.float64)
    mu = np.bincount(finv, x, len(ufid))/cnt; sd = np.sqrt(np.maximum(np.bincount(finv, x*x, len(ufid))/cnt - mu*mu, 0))
    return ((x - mu[finv])/(sd[finv] + 1e-3)).astype(np.float32)
def feats(v):
    W = {"Q": np.array([2., 6, 24, 48, 96]), "G": np.array([1., 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 42, 48, 60, 72, 84, 96]),
         "H": np.array([1., 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 42, 48])}.get(v[0])
    if W is not None:
        j = np.searchsorted(W, h, side="right") - 1; hw = np.where(j >= 0, W[np.maximum(j, 0)], 0.0).astype(np.float32)
        if "t" in v: hw = np.where(h >= 96, 96.0, np.where(j >= 0, W[np.maximum(j, 0)], 0)).astype(np.float32)
    else: hw = h
    inw = FD <= hw[:, None]; n = inw.sum(1); has = n > 0
    li = np.maximum(n - 1, 0); ar = np.arange(len(n))
    d1 = np.where(has, FV[:, 0], 0); dl = np.where(has, FV[ar, li], 0); dt1 = np.where(has, FD[:, 0], 0)
    F = {"has": has, "n": n, "d1": d1, "dt1": dt1, "dl": dl, "win": hw, "z1": zfeed(d1.astype(np.float64), has), "zl": zfeed(dl.astype(np.float64), has)}
    if "R" in v:
        dtl = np.where(has, FD[ar, li], 0)
        Vm = np.where(inw, FV, np.nan)
        with np.errstate(all="ignore"):
            F.update(dtl=dtl, dmax=np.nan_to_num(np.nanmax(np.where(inw, FV, -9), 1)*has), dmin=np.nan_to_num(np.nanmin(np.where(inw, FV, 9), 1)*has),
                     d2=np.where(n > 1, FV[:, 1], np.nan), dt2=np.where(n > 1, FD[:, 1], np.nan), d3=np.where(n > 2, FV[:, 2], np.nan),
                     zero1=has & (np.abs(d1) < 1e-6), nzero=(inw & (np.abs(FV) < 1e-6)).sum(1), nup=(inw & (FV > 1e-6)).sum(1),
                     sl1=np.where(has, d1/np.maximum(dt1, 0.25), 0), f5=C["f5"], f4=C["f4"],
                     dp1=np.where(PD[:, 0] < 1e9, PV[:, 0], np.nan), dtp1=np.where(PD[:, 0] < 1e9, PD[:, 0], np.nan), npast=(PD < 96).sum(1), tot=C["tot"],
                     d1_rel=np.where(has & (PD[:, 0] < 1e9), d1 - PV[:, 0], np.nan))
        F["zmax"] = zfeed(F["dmax"].astype(np.float64), has)
    if "P" in v:   # только прошлое + трафик добавить к X
        F.update(dp1=np.where(PD[:, 0] < 1e9, PV[:, 0], np.nan), dtp1=np.where(PD[:, 0] < 1e9, PD[:, 0], np.nan), tot=C["tot"], f5=C["f5"], f4=C["f4"])
    if "Z" in v:
        F.update(zero1=has & (np.abs(d1) < 1e-6), f5=C["f5"])
    return pd.DataFrame({k: np.asarray(x, np.float32) for k, x in F.items()}), has.mean()
fs, base_nd = ndcg_per_feed(fid[sel], zs[sel], y[sel])
dfeed = pd.Series(day[sel], index=fid[sel]).groupby(level=0).first().reindex(fs).values
fold = (ufid % 4)[finv]
for v in variants:
    X, cov = feats(v)
    raw = np.zeros(len(y))
    for k in range(4):
        tr = sel & (fold != k); te = sel & (fold == k)
        ds = lgb.Dataset(X[tr], y[tr], init_score=init[tr], free_raw_data=False)
        mdl = lgb.train(dict(objective="binary", learning_rate=0.04, num_leaves=15, min_child_samples=400, feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1,
                             lambda_l2=10, max_bin=63, num_threads=8, verbose=-1, seed=1), ds, 250)
        raw[te] = mdl.predict(X[te], raw_score=True)
    out = []
    f2, nd2 = ndcg_per_feed(fid[sel], init[sel] + 0.5*raw[sel], y[sel])
    if v == variants[0]: ref = nd2
    else:
        dv = nd2 - ref; print(f"      {v} − {variants[0]} (λ0.5): {dv.mean():+.4f} ± {dv.std()/np.sqrt(len(dv)):.4f} [" + " ".join(f"д{d} {dv[dfeed == d].mean():+.4f} ± {dv[dfeed == d].std()/np.sqrt((dfeed == d).sum()):.4f}" for d in np.unique(dfeed)) + "]", flush=True)
    for lam in (0.5, 1.0):
        f2, nd2 = ndcg_per_feed(fid[sel], init[sel] + lam*raw[sel], y[sel]); dlt = nd2 - base_nd
        out.append(f"λ{lam}: {dlt.mean():+.4f} ± {dlt.std()/np.sqrt(len(dlt)):.4f} [" + " ".join(f"д{d} {dlt[dfeed == d].mean():+.4f}" for d in np.unique(dfeed)) + "]")
    imp = pd.Series(mdl.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    print(f"[{time.time()-T0:4.0f}s] {base}/{scen}/{v:3s} покрытие {cov:.3f} | " + " | ".join(out), flush=True)
    print("      gain: " + ", ".join(f"{k} {x/imp.sum():.2f}" for k, x in imp.head(9).items()), flush=True)
