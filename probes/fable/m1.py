import os, sys
os.environ["OMP_NUM_THREADS"]="2"
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np, pyarrow.parquet as pq
from pathlib import Path
from common import parts, ndcg_per_feed
D = Path(r"D:\avitoTech\competition\competition"); R = Path(r"D:\avitoTech\competition\runs")
fid, uid, ts = [], [], []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp"])
    fid.append(t.column(0).to_numpy()); uid.append(t.column(1).to_numpy()); ts.append(t.column(2).to_numpy())
fid, uid, ts = map(np.concatenate, (fid, uid, ts))
o = np.lexsort((ts, uid)); last = np.zeros(len(fid), bool)
u_s = uid[o]; is_last = np.r_[u_s[1:] != u_s[:-1], True]; last[o] = is_last
print("лент val", len(fid), "анонимных", (uid == 0).sum(), "последних лент пользователей", last.sum())
lastset = set(fid[last].tolist()); anon = set(fid[uid == 0].tolist())
def load(run):
    t = pq.read_table(R / run / "val_pred.parquet"); d = {k: t.column(k).to_numpy() for k in t.column_names}
    o = np.lexsort((d["item_id"], d["feed_id"])); return {k: v[o] for k, v in d.items()}
def z(d):
    f, s = d["feed_id"], d["score"].astype(np.float64)
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(st)), n)
    mu = np.bincount(g, s) / n; sd = np.sqrt(np.maximum(np.bincount(g, s * s) / n - mu ** 2, 1e-12))
    return (s - mu[g]) / sd[g]
runs = ["nn_pair12_s36", "nn_pair12_s37", "nn_cv_e12s3", "nn_cv_e12s4", "nn_cv_e12", "nn_pair12_e12"]
P = {r: load(r) for r in runs if (R / r / "val_pred.parquet").exists()}
base = P["nn_pair12_s36"]; feed, tgt = base["feed_id"], base["target"]
def per(s):
    f, v = ndcg_per_feed(feed, s, tgt); return f, v
f0, _ = per(base["score"])
mL = np.array([x in lastset for x in f0.tolist()]); mA = np.array([x in anon for x in f0.tolist()])
print("run: все / только последние ленты / анонимы / не анонимы")
V = {}
for r, d in P.items():
    assert np.array_equal(d["feed_id"], feed)
    _, v = per(d["score"]); V[r] = v
    print(f"{r:16s} {v.mean():.5f} / {v[mL].mean():.5f} / {v[mA].mean():.5f} / {v[~mA].mean():.5f}")
def pr(nm, a, b):
    d = a - b
    se = lambda x: x.std() / np.sqrt(len(x))
    print(f"{nm}: все {d.mean():+.5f} ± {se(d):.5f} | последние {d[mL].mean():+.5f} ± {se(d[mL]):.5f} | анонимы {d[mA].mean():+.5f} ± {se(d[mA]):.5f}")
pr("pair s36 - trans e12s4", V["nn_pair12_s36"], V["nn_cv_e12s4"])
if "nn_pair12_e12" in V: pr("pair s36 - pair e12 (новая настройка головы)", V["nn_pair12_s36"], V["nn_pair12_e12"])
if "nn_cv_e12" in V: pr("trans e12s3 - trans e12", V["nn_cv_e12s3"], V["nn_cv_e12"])
bl = lambda rs: per(sum(z(P[r]) for r in rs))[1]
pr("бленд 4 сетей - s36", bl(["nn_pair12_s36", "nn_pair12_s37", "nn_cv_e12s3", "nn_cv_e12s4"]), V["nn_pair12_s36"])
pr("бленд 2 pair - бленд pair+trans", bl(["nn_pair12_s36", "nn_pair12_s37"]), bl(["nn_pair12_s36", "nn_cv_e12s4"]))
