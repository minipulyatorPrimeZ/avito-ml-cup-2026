# -*- coding: utf-8 -*-
"""22.11 режим поиска, H17: аудитория товара по всем показам val + test (транзитивно, одинаково для val и test).
Для товара: число показов, средний f3 / f1 показов (интерес показанных людей к категории), разброс f3, средний cos(пользователь, товар) по показам.
Признаки (лента, товар): log показов, средние аудитории, «этот пользователь против аудитории» (f3, f1, cos). Калибровка и post-hoc поверх eq_L8b на val.
Строки val сопоставлены с calib_hist.parquet по порядку (тот же обход файлов).
    python3.10 h17_audience.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")


def L(col):
    a = col.combine_chunks()
    return a.offsets.to_numpy(), a.flatten().to_numpy()


parts = {}
for split in ("val", "test"):
    meta = json.loads((DATA / split / "item_embeddings" / "data.meta").read_text())
    E = np.fromfile(DATA / split / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
    out = []
    for f in sorted(glob.glob(str(DATA / split / "impressions" / "*.parquet"))):
        t = pq.read_table(f, columns=["feed_id", "user_id", "user_embedding", "item_id", "item_id__embedding_idx", "f1", "f3"])
        co, ci = L(t.column("item_id")); _, ce = L(t.column("item_id__embedding_idx")); _, f1 = L(t.column("f1")); _, f3 = L(t.column("f3"))
        ue = np.stack(t.column("user_embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
        ue /= np.maximum(np.linalg.norm(ue, axis=1, keepdims=True), 1e-6)
        ln = np.diff(co); r = np.repeat(np.arange(t.num_rows), ln)
        ie = E[np.maximum(ce, 0)].astype(np.float32); ie /= np.maximum(np.linalg.norm(ie, axis=1, keepdims=True), 1e-6)
        cu = (ie * ue[r]).sum(1) * (ce >= 0)
        out.append(pd.DataFrame({"split": split, "fid": np.repeat(t.column("feed_id").to_numpy(), ln), "uid": np.repeat(t.column("user_id").to_numpy(), ln),
                                 "item": ci, "f1": f1, "f3": f3, "cu": cu.astype(np.float32)}))
    parts[split] = pd.concat(out, ignore_index=True)
    del E
    print(split, len(parts[split]), flush=True)
A = pd.concat(parts.values(), ignore_index=True)
ag = A.groupby("item").agg(n=("f3", "size"), m3=("f3", "mean"), s3=("f3", "std"), m1=("f1", "mean"), mcu=("cu", "mean"), nu=("uid", "nunique"))
print(f"товаров {len(ag):,}; показов на товар: медиана {ag.n.median():.0f}, доля строк val с >= 2 показами "
      f"{(parts['val'].item.map(ag.n) >= 2).mean():.3f}, с >= 5 {(parts['val'].item.map(ag.n) >= 5).mean():.3f}")

V = parts["val"].reset_index(drop=True)
C = pd.read_parquet(r"D:\avitoTech\tmp\calib_hist.parquet", columns=["fid", "uid", "day", "y", "z", "cold"])
assert np.array_equal(C.fid.values, V.fid.values)
a = ag.reindex(V.item.values)
# аудитория без самого показа (leave-one-out)
n = a.n.values
m3_loo = np.where(n > 1, (a.m3.values * n - V.f3.values) / np.maximum(n - 1, 1), np.nan)
m1_loo = np.where(n > 1, (a.m1.values * n - V.f1.values) / np.maximum(n - 1, 1), np.nan)
mcu_loo = np.where(n > 1, (a.mcu.values * n - V.cu.values) / np.maximum(n - 1, 1), np.nan)
has = n > 1
X = pd.DataFrame({"ln": np.log1p(n - 1), "m3": np.nan_to_num(m3_loo, nan=0.0), "m1": np.nan_to_num(m1_loo, nan=0.0), "mcu": np.nan_to_num(mcu_loo, nan=0.0),
                  "d3": np.where(has, V.f3.values - np.nan_to_num(m3_loo), 0.0), "d1": np.where(has, V.f1.values - np.nan_to_num(m1_loo), 0.0),
                  "dcu": np.where(has, V.cu.values - np.nan_to_num(mcu_loo), 0.0), "has": has.astype(float)})
# калибровка
_, g = np.unique(C.fid.values, return_inverse=True); F = g.max() + 1
z = C.z.values.astype(np.float64); y = C.y.values.astype(np.float64); npos = np.bincount(g, y, F)
mx = np.full(F, -1e30); np.maximum.at(mx, g, z); lse = mx + np.log(np.bincount(g, np.exp(z - mx[g]), F))
C["exp"] = np.exp(z - lse[g]) * npos[g]
for nm, v in (("средний f3 аудитории (без себя)", X.m3.where(has)), ("f3 этого − f3 аудитории", X.d3.where(has)),
              ("cos(польз., товар) этого − аудитории", X.dcu.where(has)), ("log показов", X.ln.where(has))):
    b = pd.qcut(v, 8, duplicates="drop")
    t = C.assign(b=b).groupby("b", observed=True).agg(n=("y", "size"), fact=("y", "sum"), exp=("exp", "sum"))
    t["f/e"] = (t.fact / t.exp).round(3); t["±"] = (1 / np.sqrt(t.fact.clip(lower=1))).round(3)
    print(f"\n== {nm}\n{t.to_string()}")

# post-hoc
T = lambda v_: torch.tensor(v_, dtype=torch.float64)
tg_ = torch.tensor(g)
u = C.uid.values.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
half = (np.abs(u) * 7 + (u < 0)) % 2


def fit_eval(Xm, tr):
    Xt = T(Xm); W = torch.zeros(Xm.shape[1], dtype=torch.float64, requires_grad=True); ty = T(y); npt = T(npos)
    fm_tr = np.bincount(g, (half == tr).astype(float), F) > 0

    def nll(mask):
        x = Xt @ W
        m_ = torch.full((F,), -1e30, dtype=torch.float64).scatter_reduce(0, tg_, x.detach(), "amax")
        ls = m_ + torch.log(torch.zeros(F, dtype=torch.float64).index_add(0, tg_, torch.exp(x - m_[tg_])))
        mf = T(mask.astype(float))
        return -((ty * x * mf[tg_]).sum() - (npt * ls * mf).sum()) / (ty * mf[tg_]).sum()
    opt = torch.optim.LBFGS([W], lr=1, max_iter=300, line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad(); l_ = nll(fm_tr); l_.backward(); return l_
    opt.step(cl)
    with torch.no_grad():
        return nll(~fm_tr).item(), (Xt @ W).numpy(), W.numpy()


base = np.c_[z, np.maximum(z - 1, 0), np.maximum(-z - 1, 0)]
Xs = X.values
Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
res = []; sc = np.zeros(len(C))
for tr in (0, 1):
    l0, _, _ = fit_eval(base, tr)
    l1, s1, w1 = fit_eval(np.c_[base, Xs, Xs[:, :7] * C.cold.values[:, None]], tr)
    res.append(l0 - l1); te = half != tr; sc[te] = s1[te]
    print(f"половина {tr}: выигрыш {l0 - l1:+.5f} нат/клик; веса {np.round(w1[3:11], 3)}")
fa, nd = ndcg_per_feed(C.fid.values, sc, C.y.values); fb, nb = ndcg_per_feed(C.fid.values, z, C.y.values)
dd = nd - nb; day = C.groupby("fid").day.first().reindex(fa).values
print(f"post-hoc H17: {np.mean(res):+.5f} нат/клик; NDCG {dd.mean():+.5f} ± {dd.std() / np.sqrt(len(dd)):.5f}; "
      + "; ".join(f"д{d} {dd[day == d].mean():+.5f} ± {dd[day == d].std() / np.sqrt((day == d).sum()):.5f}" for d in (16, 18)))
