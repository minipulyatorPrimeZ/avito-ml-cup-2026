"""23.11 H23: стекер на val (организаторы разрешают учиться на val/test; у других выигрыш объединения моделей ~+0.008 против нашего +0.003).
LightGBM lambdarank на лентах val: признаки — z-скоры 8 членов eq_L8b в ленте + признаки стека feats\\val (02_features.py, без pop_*).
Честная проверка: учим на дне 16 -> оцениваем день 18 и наоборот; ранняя остановка — на 20% лент обучающего дня (хэш feed_id).
Варианты: A — полный стекер; B — поправка поверх ансамбля (init_score = a * z_ens, a подобран на обучающем дне), деревья на признаках + отклонениях членов.
Сравнение — парное по лентам с eq_L8b (средний z членов)."""
import glob
import os
import sys
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

RUNS = r"D:\avitoTech\competition\runs"
MEM = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_s64",
       "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
DROP = {"pop_cand", "pop_hist", "pop_cand_rk", "target", "pos", "feed_id", "item_id", "user_id"}


def feed_z(fid, s):
    df = pd.DataFrame({"f": fid, "s": s})
    g = df.groupby("f")["s"]
    return ((df.s - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)).to_numpy()


def load_val():
    F = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(r"D:\avitoTech\feats\val\*.parquet"))], ignore_index=True)
    F = F.drop(columns=[c for c in ("pop_cand", "pop_hist", "pop_cand_rk", "pos") if c in F.columns])
    ts = pd.concat([pq.read_table(f, columns=["feed_id", "timestamp"]).to_pandas()
                    for f in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet"))])
    ts["day"] = (ts.timestamp.astype(np.int64) + 3 * 3600) // 86400 - 20702
    F = F.merge(ts[["feed_id", "day"]], on="feed_id", how="left")
    for i, m in enumerate(MEM):
        v = pq.read_table(os.path.join(RUNS, m, "val_pred.parquet"), columns=["feed_id", "item_id", "score"]).to_pandas()
        v = v.rename(columns={"score": f"m{i}"})
        F = F.merge(v, on=["feed_id", "item_id"], how="left")
        assert F[f"m{i}"].notna().all(), m
    F = F.sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    for i in range(len(MEM)):
        F[f"z{i}"] = feed_z(F.feed_id.values, F[f"m{i}"].values)
        F = F.drop(columns=[f"m{i}"])
    zc = [f"z{i}" for i in range(len(MEM))]
    F["z_ens"] = F[zc].mean(1)
    F["z_ens_r"] = feed_z(F.feed_id.values, F.z_ens.values)
    F["z_std"] = F[zc].std(1)
    F["z_pair_tr"] = F[zc[:4]].mean(1) - F[zc[4:]].mean(1)
    return F


def fit_alpha(z, fid, y):
    # скаляр a для softmax по ленте: максимум правдоподобия кликов (сетка)
    best, ba = -1e18, 1.0
    _, inv = np.unique(fid, return_inverse=True)
    for a in np.linspace(0.3, 3.0, 28):
        s = a * z
        mx = np.zeros(inv.max() + 1) - 1e9
        np.maximum.at(mx, inv, s)
        lse = np.log(np.bincount(inv, np.exp(s - mx[inv]))) + mx
        ll = (y * s).sum() - (np.bincount(inv, y) * lse).sum()
        if ll > best:
            best, ba = ll, a
    return ba


def run(F, feats, train_day, test_day, variant):
    tr = F[F.day == train_day]
    te = F[F.day == test_day]
    h = np.array([zlib.crc32(int(x).to_bytes(8, "little", signed=True)) % 5 for x in tr.feed_id.values])
    fit, es = tr[h != 0], tr[h == 0]
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[1000], learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=6,
                  lambdarank_truncation_level=1000)
    init = {}
    if variant == "B":
        a = fit_alpha(fit.z_ens.values, fit.feed_id.values, fit.target.values.astype(float))
        init = {k: a * d.z_ens.values for k, d in (("fit", fit), ("es", es), ("te", te))}
    grp = lambda d: d.groupby("feed_id", sort=False).size().values  # noqa: E731
    dfit = lgb.Dataset(fit[feats], fit.target, group=grp(fit), init_score=init.get("fit"))
    des = lgb.Dataset(es[feats], es.target, group=grp(es), init_score=init.get("es"), reference=dfit)
    bst = lgb.train(params, dfit, num_boost_round=1500, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
    p = bst.predict(te[feats], num_iteration=bst.best_iteration)
    if variant == "B":
        p = p + init["te"]
    fids, r1 = ndcg_per_feed(te.feed_id.values, p, te.target.values)
    _, r0 = ndcg_per_feed(te.feed_id.values, te.z_ens.values, te.target.values)
    d = r1 - r0
    imp = pd.Series(bst.feature_importance("gain"), index=feats).sort_values(ascending=False)
    return d, bst.best_iteration, imp, r0.mean(), r1.mean()


F = load_val()
print("строк", len(F), "лент", F.feed_id.nunique(), "дни", F.day.value_counts().to_dict(), flush=True)
base = [c for c in F.columns if c not in DROP and c not in ("day",)]
zc = [f"z{i}" for i in range(len(MEM))] + ["z_ens", "z_ens_r", "z_std", "z_pair_tr"]
feat_only = [c for c in base if c not in zc]
for variant, feats in (("A", base), ("B", feat_only + ["z_std", "z_pair_tr"] + [f"z{i}" for i in range(len(MEM))])):
    ds = []
    for trd, ted in ((16, 18), (18, 16)):
        d, it, imp, r0, r1 = run(F, feats, trd, ted, variant)
        ds.append(d)
        print(f"{variant}: учим д{trd} -> д{ted}: eq_L8b {r0:.5f} -> стекер {r1:.5f}, разница {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}, деревьев {it}", flush=True)
        print("   топ признаков:", ", ".join(f"{k} {v / imp.sum():.2f}" for k, v in imp.head(10).items()), flush=True)
    d = np.concatenate(ds)
    print(f"{variant}: ИТОГ {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (лент {len(d)})", flush=True)
