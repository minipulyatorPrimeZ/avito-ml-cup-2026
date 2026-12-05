"""ДИАГНОСТИКА (не для финала): поправка «опережающий f5» (Fable, REPORT_C, K1) поверх eq_n4s (4 сети новой настройки + 2·tr_stack5).
Декодер — по c7_traindec.py: LGB-остаток на 32 OOF-файлах train, поток будущего 14 файлов, сдвиг = логит(OOF nn_pair12_s36 + кубика по log pos), λ = 1.
val: поток val ∪ test строго позже (проверка воспроизведения +0.0027); test: поток только test (как будет у организаторов).
Итог: runs\\eq_n4s_f5lead\\submission.parquet (+ копия submission_eq_n4s_f5lead.parquet)."""
import ctypes
import os
import sys

os.environ["OMP_NUM_THREADS"] = "4"
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

sys.path.insert(0, r"D:\avitoTech\competition")
sys.path.insert(0, r"D:\avitoTech\tmp\fable")
from common import ndcg_per_feed  # noqa: E402

R = r"D:\avitoTech\competition\runs"
DATA = r"D:\avitoTech\competition\competition"
MEMBERS = ["nn_cv_e12s3", "nn_cv_e12s4", "nn_pair12_s36", "nn_pair12_s37", "tr_stack5", "tr_stack5"]
BIG = np.int64(2 ** 31 - 1)
src = open(r"D:\avitoTech\tmp\fable\c7_traindec.py", encoding="utf-8").read()
ns = {}
exec(src[src.index("def fut2"):src.index("vt = pd.read_parquet")], {"np": np, "pd": pd}, ns)   # fut2, eod из c7
fut2 = ns["fut2"]

vt = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c1_vt.parquet")
print("c1_vt:", list(vt.columns), vt.split.value_counts().to_dict(), flush=True)


def add_z(df, fname):
    zs = np.zeros(len(df))
    for n in MEMBERS:
        p = pd.read_parquet(os.path.join(R, n, fname))[["feed_id", "item_id", "score"]].groupby(["feed_id", "item_id"], as_index=False).score.mean()
        g = p.groupby("feed_id").score
        p["z"] = (p.score - g.transform("mean")) / (g.transform("std") + 1e-9)
        m = df[["feed", "item_id"]].merge(p[["feed_id", "item_id", "z"]], left_on=["feed", "item_id"], right_on=["feed_id", "item_id"], how="left")
        assert m.z.notna().mean() > 0.999, (n, fname, m.z.notna().mean())
        zs += m.z.fillna(0).values
    return zs


v0 = vt[vt.split == 0].copy().reset_index(drop=True)
t0 = vt[vt.split == 1].copy().reset_index(drop=True)
v0["zs"] = add_z(v0, "val_pred.parquet")
t0["zs"] = add_z(t0, "submission.parquet")
ae = LogisticRegression(C=100).fit(v0[["zs"]], v0.target).coef_[0, 0]
day = (v0.ts + 3 * 3600) // 86400 - 20702
fday = pd.Series(day.values, index=v0.feed.values).groupby(level=0).first()


def nd(df, sc):
    f, y = ndcg_per_feed(df.feed.values, np.asarray(sc), df.target.values)
    return pd.Series(y, index=f)


base = nd(v0, v0.zs.values)
print(f"eq_n4s на val: {base.mean():.5f}; коэф. логита {ae:.3f}", flush=True)
tr0 = pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\c4_tr.parquet")
gz = tr0.groupby("feed").score
tr0["z1"] = ((tr0.score - gz.transform("mean")) / (gz.transform("std") + 1e-9)).fillna(0)
stream = tr0[tr0.fi < 14]
FUT = [f"d5n{k}" for k in (1, 2, 3)] + [f"dtn{k}" for k in (1, 2, 3)] + ["nfut", "d5l", "dtl"]
COLS = ["f5", "f4"] + FUT
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
         reg_lambda=10, verbose=-1, n_jobs=4)
F = fut2(tr0, stream, np.full(len(tr0), BIG))
rs = np.random.RandomState(1)
k = ((F.nfut > 0) | (rs.rand(len(tr0)) < 0.2)).values
tr = pd.concat([tr0[k], F[k]], axis=1)
w = np.where(tr.nfut > 0, 1.0, 5.0)
lp = np.log1p(tr.pos.values.astype(np.float64))
X0 = np.c_[tr.z1.values, lp, lp ** 2, lp ** 3]
lr = LogisticRegression(C=100, max_iter=300).fit(X0, tr.target, sample_weight=w)
off = X0 @ lr.coef_[0] + lr.intercept_[0]
models = [lgb.LGBMClassifier(random_state=sd, **P).fit(tr[COLS], tr.target, sample_weight=w, init_score=off) for sd in (0, 1)]
print(f"декодер обучен: строк {len(tr):,}, покрытие train {(F.nfut > 0).mean():.3f}", flush=True)


def corr(df, stream_df):
    Fx = fut2(df, stream_df, np.full(len(df), BIG))
    X = pd.concat([df, Fx], axis=1)
    return sum(m.predict(X[COLS], raw_score=True) for m in models) / 2, (Fx.nfut > 0).mean()


rv, cov_v = corr(v0, vt)
d = nd(v0, ae * v0.zs.values + rv) - base
dd = fday.reindex(d.index)
print(f"val (поток val ∪ test, покрытие {cov_v:.3f}): {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} | д16 {d[dd == 16].mean():+.5f} д18 {d[dd == 18].mean():+.5f}", flush=True)
rt, cov_t = corr(t0, t0)
print(f"test (поток только test): покрытие {cov_t:.3f}", flush=True)
out = os.path.join(R, "eq_n4s_f5lead")
os.makedirs(out, exist_ok=True)
sc = (ae * t0.zs.values + rt).astype(np.float32)
s = pq.read_table(os.path.join(DATA, "sample_submission.parquet"), columns=["feed_id", "item_id"]).to_pandas()
sub = s.merge(pd.DataFrame({"feed_id": t0.feed.values, "item_id": t0.item_id.values, "score": sc}), on=["feed_id", "item_id"], how="left")
assert sub.score.notna().all() and len(sub) == len(s), (sub.score.isna().sum(), len(sub), len(s))
tb = pa.table({"feed_id": sub.feed_id.values.astype(np.int32), "item_id": sub.item_id.values.astype(np.int32), "score": sub.score.values.astype(np.float32)})
pq.write_table(tb, os.path.join(out, "submission.parquet.tmp"))
os.replace(os.path.join(out, "submission.parquet.tmp"), os.path.join(out, "submission.parquet"))
pq.write_table(tb, os.path.join(out, "submission_eq_n4s_f5lead.parquet"))
print(f"локальный экспорт: {out}, строк {len(sub):,}", flush=True)
