# G4: LGB-остаток (K1) поверх СМЕШАННЫХ блендов (часть сетей с каналом) и честный прошлый канал Δf5 «назад»; val2 q>0.9, поток rnd, CV по лентам
import sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
T0 = time.time()
C = np.load(r"D:\avitoTech\tmp\fable\cache\ee2_val2.npz")
fid, ts, y, item = C["fid"], C["ts"], C["y"], C["item"]
o = np.lexsort((item, fid)); keyc = fid[o]*(1 << 32) + item[o]
R = r"D:\avitoTech\competition\runs" + "\\"
def rd(r, fn):
    t = pq.read_table(R + r + "\\" + fn, columns=["feed_id", "item_id", "score"]).to_pandas()
    g = t.groupby("feed_id").score; z = ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).values
    kp = t.feed_id.values.astype(np.int64)*(1 << 32) + t.item_id.values.astype(np.int64)
    op = np.argsort(kp); j = np.searchsorted(kp[op], keyc); assert (kp[op][j] == keyc).all()
    zz = np.empty(len(fid), np.float32); zz[o] = z[op][j]; return zz
SUF = {"N": "", "S29": "_c0", "S28": "_c1"}
Zc = {}
def Zg(name, scen):
    k = (name, scen if name[0] == "L" else "N")
    if k not in Zc:
        run = {"L21": "far_leadr", "L22": "far_leadr_s22", "B21": "far_imlp", "B22": "far_imlp_s22", "B23": "far_imlp_s23"}[name]
        Zc[k] = rd(run, f"val2_pred_rnd{SUF[scen]}.parquet" if name[0] == "L" else "val2_pred.parquet")
    return Zc[k]
day = (ts + 3*3600)//86400 - 20702
ufid, finv = np.unique(fid, return_inverse=True); cnt = np.bincount(finv).astype(np.float64)
def zfeed(x):
    mu = np.bincount(finv, x)/cnt; sd = np.sqrt(np.maximum(np.bincount(finv, x*x)/cnt - mu*mu, 0)); return ((x - mu[finv])/(sd[finv] + 1e-3)).astype(np.float32)
FD, FV, PD, PV = C["FD"], C["FV"], C["PD"], C["PV"]
W = np.array([2., 6, 24, 48, 96])
def feats(scen, v):
    endd = {"N": np.full_like(day, 13), "S29": day, "S28": day + 1}[scen]
    h = np.minimum(((endd + 20702 + 1)*86400 - 3*3600 - ts)/3600.0, 96.0)
    F = {}
    if "Q" in v:
        j = np.searchsorted(W, h, side="right") - 1; hw = np.where(j >= 0, W[np.maximum(j, 0)], 0.0)
        inw = FD <= hw[:, None]; n = inw.sum(1); has = n > 0; li = np.maximum(n - 1, 0); ar = np.arange(len(n))
        d1 = np.where(has, FV[:, 0], 0); dl = np.where(has, FV[ar, li], 0)
        F.update(has=has, n=n, d1=d1, dt1=np.where(has, FD[:, 0], 0), dl=dl, win=hw, z1=zfeed(d1.astype(np.float64)), zl=zfeed(dl.astype(np.float64)))
    if "p" in v:   # честное прошлое: предыдущий показ товара в потоке не дальше 96 ч
        hp = PD[:, 0] <= 96; dp = np.where(hp, PV[:, 0], 0.0)
        F.update(p_has=hp, p_d=dp, p_dt=np.where(hp, PD[:, 0], 0), p_z=zfeed(dp.astype(np.float64)), p_n=(PD <= 96).sum(1))
    return pd.DataFrame({k: np.asarray(x, np.float32) for k, x in F.items()})
fold = (ufid % 4)[finv]
def run(base, scen, v, rounds=250):
    names = base.split("+"); zs = sum(Zg(nm, scen) for nm in names)/len(names)
    sel = np.ones(len(day), bool) if scen != "S28" else day <= 12
    a, b = 1.0, np.log(y.mean()/(1 - y.mean()))
    for _ in range(30):
        p = 1/(1 + np.exp(-(a*zs + b))); g0 = (p - y).sum(); g1 = ((p - y)*zs).sum(); w = p*(1 - p)
        H = np.array([[w.sum(), (w*zs).sum()], [(w*zs).sum(), (w*zs*zs).sum()]]); d = np.linalg.solve(H, [g0, g1]); b -= d[0]; a -= d[1]
    init = (a*zs + b).astype(np.float64)
    fs, base_nd = ndcg_per_feed(fid[sel], zs[sel], y[sel])
    dfeed = pd.Series(day[sel], index=fid[sel]).groupby(level=0).first().reindex(fs).values
    X = feats(scen, v); raw = np.zeros(len(y))
    for k in range(4):
        tr = sel & (fold != k); te = sel & (fold == k)
        mdl = lgb.train(dict(objective="binary", learning_rate=0.04, num_leaves=15, min_child_samples=400, feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1,
                             lambda_l2=10, max_bin=63, num_threads=6, verbose=-1, seed=1), lgb.Dataset(X[tr], y[tr], init_score=init[tr]), rounds)
        raw[te] = mdl.predict(X[te], raw_score=True)
    out = []
    for lam in (0.5, 1.0):
        f2, nd2 = ndcg_per_feed(fid[sel], init[sel] + lam*raw[sel], y[sel]); dlt = nd2 - base_nd
        out.append(f"λ{lam}: {dlt.mean():+.4f} ± {dlt.std()/np.sqrt(len(dlt)):.4f} [" + " ".join(f"д{d} {dlt[dfeed == d].mean():+.4f}" for d in np.unique(dfeed) if d <= 13) + "]")
    print(f"[{time.time()-T0:4.0f}s] база {base:22s} (NDCG {base_nd.mean():.5f}) {scen:3s} признаки {v:3s} | " + " | ".join(out), flush=True)
    return pd.Series(nd2 if False else ndcg_per_feed(fid[sel], init[sel] + 0.5*raw[sel], y[sel])[1], index=fs)
for job in sys.argv[1:]:
    base, scen, v = job.split(":"); run(base, scen, v)
