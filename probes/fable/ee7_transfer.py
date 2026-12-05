"""E7: декодер (LGB-остаток) учится на val2 q>0.9 (поток случайных лент, окно «свой день» или случайное), применяется к настоящему val, окно «свой день» (аналог 29.09).
База: far_imlp (3 сида) или far_leadr (2 сида, val_pred «свой день»). Варианты окна: Q (2,6,24,48), G (частая сетка)."""
import sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
sys.path.insert(0, "D:/avitoTech/competition")
from common import ndcg_per_feed
T0 = time.time()
R = "D:/avitoTech/competition/runs/"
GR = {"Q": np.array([2., 6, 24, 48, 96]), "G": np.array([1., 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 42, 48, 60, 72, 84, 96])}
def load(path, runs):
    C = dict(np.load(path)); fid, item = C["fid"], C["item"]; o = np.lexsort((item, fid)); keyc = fid[o]*(1 << 32) + item[o]; zs = 0
    for r, fn in runs:
        t = pq.read_table(R + r + "/" + fn, columns=["feed_id", "item_id", "score"]).to_pandas()
        g = t.groupby("feed_id").score; z = ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).values
        kp = t.feed_id.values.astype(np.int64)*(1 << 32) + t.item_id.values.astype(np.int64); op = np.argsort(kp); j = np.searchsorted(kp[op], keyc)
        zz = np.empty(len(fid), np.float32); zz[o] = z[op][j]; zs = zs + zz
    C["zs"] = zs/len(runs); C["day"] = (C["ts"] + 3*3600)//86400 - 20702
    C["finv"] = np.unique(fid, return_inverse=True)[1]
    return C
def zfeed(C, x):
    f = C["finv"]; nf = f.max() + 1; cnt = np.bincount(f, minlength=nf).astype(np.float64)
    mu = np.bincount(f, x, nf)/cnt; sd = np.sqrt(np.maximum(np.bincount(f, x*x, nf)/cnt - mu*mu, 0)); return ((x - mu[f])/(sd[f] + 1e-3)).astype(np.float32)
def feats(C, h, v):
    W = GR[v]; j = np.searchsorted(W, h, side="right") - 1; hw = np.where(j >= 0, W[np.maximum(j, 0)], 0.0).astype(np.float32)
    FD, FV = C["FD"], C["FV"]; inw = FD <= hw[:, None]; n = inw.sum(1); has = n > 0; li = np.maximum(n - 1, 0); ar = np.arange(len(n))
    d1 = np.where(has, FV[:, 0], 0); dl = np.where(has, FV[ar, li], 0); dt1 = np.where(has, FD[:, 0], 0)
    return pd.DataFrame({"has": has, "n": n, "d1": d1, "dt1": dt1, "dl": dl, "win": hw, "z1": zfeed(C, d1.astype(np.float64)), "zl": zfeed(C, dl.astype(np.float64))}).astype(np.float32), has.mean()
def own(C, k=0): return np.minimum(((C["day"] + k + 20702 + 1)*86400 - 3*3600 - C["ts"])/3600.0, 96.0)
for base in sys.argv[1].split(","):
    tr_runs = {"imlp": [(r, "val2_pred.parquet") for r in ("far_imlp", "far_imlp_s22", "far_imlp_s23")], "leadr": [(r, "val2_pred_rnd.parquet") for r in ("far_leadr", "far_leadr_s22")]}[base]
    A = load("D:/avitoTech/tmp/fable/cache/ee2_val2.npz", tr_runs); B = load("D:/avitoTech/tmp/fable/cache/ee5_val.npz", [(r, "val_pred.parquet") for r, _ in tr_runs])
    y, zs = A["y"], A["zs"]; a, b = 1.0, np.log(y.mean()/(1 - y.mean()))
    for _ in range(30):
        p = 1/(1 + np.exp(-(a*zs + b))); w = p*(1 - p); H = np.array([[w.sum(), (w*zs).sum()], [(w*zs).sum(), (w*zs*zs).sum()]]); d = np.linalg.solve(H, [(p - y).sum(), ((p - y)*zs).sum()]); b -= d[0]; a -= d[1]
    fs, nd0 = ndcg_per_feed(B["fid"], B["zs"], B["y"]); dB = pd.Series(B["day"], index=B["fid"]).groupby(level=0).first().reindex(fs).values
    print(f"база {base}: a={a:.3f}, val NDCG базы {nd0.mean():.5f}", flush=True)
    rng = np.random.default_rng(0); ref = None
    for mode in (["own", "rand"] if base == "imlp" else ["nat"]):
        for v in ("Q", "G"):
            if mode == "own": hA = own(A)                                   # окно «свой день»
            elif mode == "nat": hA = np.minimum(((13 + 20702 + 1)*86400 - 3*3600 - A["ts"])/3600.0, 96.0)   # как сеть оценивалась на val2: до конца дня 13
            else:                                                           # случайное окно на ленту: U(0, 1)^1.5 * доступное до конца дня 13
                av = np.minimum(((13 + 20702 + 1)*86400 - 3*3600 - A["ts"])/3600.0, 96.0); u = rng.uniform(0, 1, A["finv"].max() + 1)**1.5; hA = av*u[A["finv"]]
            if base == "leadr" and v == "Q": continue
            XA, _ = feats(A, hA, v); XB, cov = feats(B, own(B), v)
            m = lgb.train(dict(objective="binary", learning_rate=0.04, num_leaves=15, min_child_samples=400, feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10,
                               max_bin=63, num_threads=8, verbose=-1, seed=1), lgb.Dataset(XA, y, init_score=a*zs + b), 250)
            raw = m.predict(XB, raw_score=True); s = f"[{time.time()-T0:4.0f}s] {base} обучение {mode}/{v}, val «свой день» покрытие {cov:.3f}:"
            for lam in (0.5, 1.0):
                _, nd = ndcg_per_feed(B["fid"], a*B["zs"] + lam*raw, B["y"]); dl = nd - nd0
                s += f" λ{lam} {dl.mean():+.4f} ± {dl.std()/np.sqrt(len(dl)):.4f} [д16 {dl[dB == 16].mean():+.4f} д18 {dl[dB == 18].mean():+.4f}]"
                if lam == 1.0:
                    if v == "Q": ref = nd
                    elif ref is not None: dv = nd - ref; s += f" | G−Q {dv.mean():+.4f} ± {dv.std()/np.sqrt(len(dv)):.4f}"
            print(s, flush=True)
