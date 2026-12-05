# G6: дешёвый аналог стека на 32 OOF-файлах: LGB lambdarank (CV по файлам 4 фолда) на OOF-скорах сетей + ручные признаки ± канал; оценка на случайных лентах q>0.9
import sys, time, glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
T0 = time.time()
C = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_rows.npz"); nets = [n.replace("nn_", "") for n in C["nets"]]; Z = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_z.npy", mmap_mode="r")
feed, item, y, ts, q, fidx = C["feed"], C["item"], C["y"], C["ts"], C["q"], C["fidx"]
N = len(y); day = (ts + 3*3600)//86400 - 20702
z = lambda k: np.asarray(Z[:, nets.index(k)])
# ручные признаки из feats\train (те же 32 файла), выравнивание по ленте
HC = ["f1", "f2", "f3", "f4", "f5", "f1_z", "f3_z", "f5_z", "f5_rk", "n_cand", "hist_len", "user_cos", "user_cos_rk", "h_max", "h_max20", "h_top5", "h_max_rk", "h_decay", "cat_share", "cat_cnt20", "cat_feed_share", "hour", "h_max_et1", "user_hist_cos"]
ff = sorted(glob.glob(r"D:\avitoTech\feats\train\*.parquet")); H = np.zeros((N, len(HC)), np.float32); p0 = 0
for fi, f in enumerate(ff):
    t = pq.read_table(f, columns=HC + ["feed_id", "item_id"]); m = np.flatnonzero(fidx == fi); assert len(m) == t.num_rows, (fi, len(m), t.num_rows)
    fo = t.column("feed_id").to_numpy(); oo = np.argsort(fo, kind="stable"); orow = m[np.argsort(feed[m], kind="stable")]
    assert (item[orow] == t.column("item_id").to_numpy()[oo]).all()
    for k, c in enumerate(HC): H[orow, k] = t.column(c).to_numpy()[oo]
print(f"[{time.time()-T0:.0f}s] ручные признаки загружены", flush=True)
# канал, как в сети при OOF-предсказании (всё доступное окно; 96 ч у дней 0–4) и вариант «окно ≤ 48 ч»
W = np.array([2., 6, 24, 48, 96]); end_day = np.where(day <= 8, 8, 13); av = np.clip(((end_day + 20702 + 1)*86400 - 3*3600 - ts)/3600.0, 0, 1e4)
st = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]; ln = np.diff(np.r_[st, N]); gid = np.repeat(np.arange(len(st)), ln)
def zf(x):
    mu = np.bincount(gid, x)/ln; sd = np.sqrt(np.maximum(np.bincount(gid, x*x)/ln - mu*mu, 0)); return ((x - mu[gid])/(sd[gid] + 1e-3)).astype(np.float32)
def lead(hmax):
    j = np.searchsorted(W, np.minimum(av, hmax), side="right") - 1; ok = j >= 0; jc = np.maximum(j, 0); ar = np.arange(N)
    n = np.where(ok, C["n"][ar, jc], 0); has = n > 0; d1 = np.where(has, C["d51"], 0).astype(np.float64); dl = np.where(has, C["d5l"][ar, jc], 0).astype(np.float64)
    return np.stack([has, np.log1p(n), d1, np.where(has, np.log1p(np.minimum(C["dt1"], 1e4)), 0), dl, np.where(ok, np.log1p(W[jc]), 0), zf(d1), zf(dl)], 1).astype(np.float32)
LF = lead(96.0)
L, P1, P2, T1, T2 = "pair12_lead_s49", "pair12_imlp_s45", "pair12_imlp_s47", "cv_imlp_s46", "cv_imlp_s48"
ZN = {k: z(k) for k in [L, P1, P2, T1, T2, "pair12_s36", "cv_e12s4", "pair24_s38"]}
fold = fidx % 4; rnd = q > 0.9
def fit(cols, tag, rounds=400):
    X = np.concatenate([c if c.ndim == 2 else c[:, None] for c in cols], 1); pred = np.zeros(N, np.float32)
    for k in range(4):
        tr = fold != k; te = (fold == k) & rnd
        ds = lgb.Dataset(X[tr], y[tr], group=np.diff(np.r_[np.flatnonzero(np.r_[True, gid[tr][1:] != gid[tr][:-1]]), tr.sum()]))
        mdl = lgb.train(dict(objective="lambdarank", learning_rate=0.05, num_leaves=31, min_child_samples=500, feature_fraction=0.5, lambda_l2=10, max_bin=127, num_threads=6, verbose=-1, seed=1,
                             lambdarank_truncation_level=1000), ds, rounds)
        pred[te] = mdl.predict(X[te]); print(f"[{time.time()-T0:.0f}s] {tag} фолд {k}", flush=True)
    return zf(pred.astype(np.float64))
S = {}
base_nets = [ZN[k] for k in [P1, P2, T1, T2, "pair12_s36", "cv_e12s4", "pair24_s38"]]
S["st_noch"] = fit([H] + base_nets, "стек без канала (7 сетей без канала + ручные)")
S["st_chL"] = fit([H] + base_nets + [ZN[L]], "стек + OOF сети с каналом")
S["st_chLF"] = fit([H] + base_nets + [ZN[L], LF], "стек + OOF сети с каналом + признаки канала")
S["st_F"] = fit([H] + base_nets + [LF], "стек + признаки канала (без сети с каналом)")
np.savez(r"D:\avitoTech\tmp\fable\cache\g\stack_pred.npz", **S)
m = rnd; fm, ym = feed[m], y[m]
def nd(s):
    f, v = ndcg_per_feed(fm, s[m], ym); return pd.Series(v, index=f)
def E(spec): return sum(w*(ZN[k] if k in ZN else S[k]) for k, w in spec.items())/sum(spec.values())
def rep(la, a, b):
    x = (nd(E(a)) - nd(E(b))).values; print(f"  {la:64s} {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f}")
T4 = {P1: 1, P2: 1, T1: 1, T2: 1}; A = {L: 2, T1: 1, T2: 1}
for k in S: print(f"  {k}: {nd(S[k]).mean():.5f}")
print(f"  T4 {nd(E(T4)).mean():.5f}; A=2L+T1+T2 {nd(E(A)).mean():.5f}")
rep("T4 + 2·стек без канала (вес стека 1/3) − T4  [аналог eq_t2s]", {**T4, "st_noch": 2}, T4)
rep("A − T4", A, T4)
for w in (1, 2, 4):
    rep(f"A + {w}·стек без канала − A", {**A, "st_noch": w}, A)
    rep(f"A + {w}·стек с OOF сети с каналом − A", {**A, "st_chL": w}, A)
    rep(f"A + {w}·стек с OOF + признаки канала − A", {**A, "st_chLF": w}, A)
    rep(f"A + {w}·стек с признаками канала (без сети) − A", {**A, "st_F": w}, A)
rep("стек chLF один − A", {"st_chLF": 1}, A); rep("стек chLF − стек без канала", {"st_chLF": 1}, {"st_noch": 1}); rep("стек F − стек без канала", {"st_F": 1}, {"st_noch": 1}); rep("стек chL − стек без канала", {"st_chL": 1}, {"st_noch": 1})
rep("T4 + 2·стек F − T4 (канал только через стек)", {**T4, "st_F": 2}, T4); rep("T4 + 2·стек chLF − T4", {**T4, "st_chLF": 2}, T4)
