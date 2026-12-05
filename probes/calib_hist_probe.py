# -*- coding: utf-8 -*-
"""22.11 режим поиска: гипотеза из чтения провалов — ансамбль eq_L8b переоценивает почти-копии событий истории (cos ≥ 0.97)?
Для всех кандидатов val: max cos с историей (smax), число событий с cos > 0.95, тип/источник ближайшего события, глубина ближайшего события,
есть ли категория в истории и как давно. Калибровка «факт / ожидание» по корзинам (ожидание — условный логит по ленте на z ансамбля),
и post-hoc выигрыш корзин поверх ансамбля (нат/клик, половины пользователей; NDCG по дням).
    python3.10 calib_hist_probe.py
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
meta = json.loads((DATA / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(DATA / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"])).astype(np.float32)
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
ens = pd.read_parquet(r"D:\avitoTech\tmp\ens_L8b_val.parquet")
ek = ens.feed_id.values.astype(np.int64) * (1 << 32) + ens.item_id.values.astype(np.int64)
o = np.argsort(ek, kind="stable"); ek, esc = ek[o], ens.score.values[o]


def L(col):
    a = col.combine_chunks()
    return a.offsets.to_numpy(), a.flatten().to_numpy()


cols = {k: [] for k in ["fid", "uid", "day", "y", "z", "smax", "n95", "aet", "asrc", "adep", "catn", "catfirst", "cold", "f3", "f4"]}
for f in sorted(glob.glob(str(DATA / "val" / "impressions" / "*.parquet"))):
    t = pq.read_table(f)
    cv = np.load(Path(r"D:\avitoTech\feats\covis_nn\val") / (Path(f).name + ".npz"))["x3"]
    fid = t.column("feed_id").to_numpy(); uid = t.column("user_id").to_numpy(); ts = t.column("timestamp").to_numpy()
    co, ci = L(t.column("item_id")); _, ce = L(t.column("item_id__embedding_idx")); _, cc = L(t.column("category_id")); _, tg = L(t.column("target"))
    _, f3 = L(t.column("f3")); _, f4 = L(t.column("f4"))
    ho, _ = L(t.column("history__item_id")); _, he = L(t.column("history__item_id__embedding_idx")); _, hc = L(t.column("history__category_id"))
    _, het = L(t.column("history__event_type")); _, hes = L(t.column("history__event_source"))
    for i in range(t.num_rows):
        a0, a1 = co[i], co[i + 1]; b0, b1 = ho[i], min(ho[i + 1], ho[i] + 256); n = a1 - a0
        key = np.int64(fid[i]) * (1 << 32) + ci[a0:a1].astype(np.int64)
        j = np.searchsorted(ek, key)
        cols["z"].append(esc[j])
        hemb = he[b0:b1]; ok = hemb >= 0; hp = np.nonzero(ok)[0]
        cemb = ce[a0:a1]
        if len(hp):
            S = (E[np.maximum(cemb, 0)] * (cemb >= 0)[:, None]) @ E[hemb[ok]].T
            am = S.argmax(1); smax = S.max(1); n95 = (S > 0.95).sum(1)
            aet = het[b0:b1][hp[am]]; asrc = hes[b0:b1][hp[am]]; adep = hp[am]
        else:
            smax = np.full(n, -1.0); n95 = np.zeros(n, int); aet = np.full(n, -1); asrc = np.full(n, -1); adep = np.full(n, -1)
        hcat = hc[b0:b1]
        cat = cc[a0:a1]
        catn = np.array([(hcat == c).sum() for c in cat])
        catfirst = np.array([np.argmax(hcat == c) if (hcat == c).any() else -1 for c in cat])
        for k, v in (("fid", np.full(n, fid[i])), ("uid", np.full(n, uid[i])), ("day", np.full(n, (ts[i] + 3 * 3600) // 86400 - 20702)),
                     ("y", tg[a0:a1]), ("smax", smax), ("n95", n95), ("aet", aet), ("asrc", asrc), ("adep", adep), ("catn", catn),
                     ("catfirst", catfirst), ("cold", cv[a0:a1, 2] == 0), ("f3", f3[a0:a1]), ("f4", f4[a0:a1])):
            cols[k].append(v)
D = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
D.to_parquet(r"D:\avitoTech\tmp\calib_hist.parquet", index=False)
print(f"кандидатов {len(D):,}, лент {D.fid.nunique():,}, позитивов {int(D.y.sum()):,}")

# ожидание: условный логит по ленте на z (beta по всем лентам)
_, g = np.unique(D.fid.values, return_inverse=True); F = g.max() + 1
y = D.y.values.astype(np.float64); z = D.z.values.astype(np.float64)
npos = np.bincount(g, y, F)


def lse_group(x):
    mx = np.full(F, -1e30); np.maximum.at(mx, g, x)
    return mx + np.log(np.bincount(g, np.exp(x - mx[g]), F))


best = None
for b in np.linspace(0.5, 3.0, 26):
    ll = (y * b * z).sum() - (npos * lse_group(b * z)).sum()
    if best is None or ll > best[0]:
        best = (ll, b)
beta = best[1]
p = np.exp(beta * z - lse_group(beta * z)[g]) * npos[g]
D["exp"] = p
print(f"beta {beta:.2f}")


def calib(name, key):
    t = D.groupby(key).agg(n=("y", "size"), fact=("y", "sum"), exp=("exp", "sum"))
    t["f/e"] = t.fact / t.exp
    t["±"] = 1 / np.sqrt(t.fact.clip(lower=1))
    print(f"\n== {name}\n" + t[t.n > 2000].round(3).to_string())


D["smax_b"] = pd.cut(D.smax, [-1.1, 0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1.01])
calib("max cos с историей", "smax_b")
D["n95_b"] = D.n95.clip(upper=8)
calib("число событий истории с cos > 0.95", "n95_b")
D["near_dup"] = np.where(D.smax >= 0.97, D.aet.astype(str) + "/" + D.asrc.astype(str), "нет")
calib("тип/источник ближайшего события при cos ≥ 0.97", "near_dup")
D["dep_b"] = np.where(D.smax >= 0.95, pd.cut(D.adep, [-1, 0, 2, 5, 10, 30, 100, 256]).astype(str), "cos<0.95")
calib("глубина ближайшего события (cos ≥ 0.95)", "dep_b")
D["catf_b"] = pd.cut(D.catfirst, [-2, -1, 0, 2, 5, 10, 30, 100, 256]).astype(str)
calib("давность категории в истории (первое событие категории)", "catf_b")

# post-hoc: корзины поверх z
T = lambda v: torch.tensor(v, dtype=torch.float64)
tg_ = torch.tensor(g)
u = D.uid.values.copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
half = ((u * 2654435761) % 1000003) % 2


def design(extra):
    return np.c_[z, np.maximum(z - 1, 0), np.maximum(-z - 1, 0), extra]


def fit_eval(X, tr):
    Xt = T(X); W = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); ty = T(y)
    fm_tr = np.bincount(g, (half == tr).astype(float), F) > 0
    npt = T(npos)

    def nll(mask):
        x = Xt @ W
        mx = torch.full((F,), -1e30, dtype=torch.float64).scatter_reduce(0, tg_, x.detach(), "amax")
        lse = mx + torch.log(torch.zeros(F, dtype=torch.float64).index_add(0, tg_, torch.exp(x - mx[tg_])))
        mf = T(mask.astype(float))
        return -((ty * x * mf[tg_]).sum() - (npt * lse * mf).sum()) / (ty * mf[tg_]).sum()
    opt = torch.optim.LBFGS([W], lr=1, max_iter=300, line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad(); l_ = nll(fm_tr); l_.backward(); return l_
    opt.step(cl)
    with torch.no_grad():
        return nll(~fm_tr).item(), (Xt @ W).numpy()


def onehot(col):
    d = pd.get_dummies(D[col].astype(str), drop_first=True)
    return d.values.astype(float)


for nm, extra in (("корзины max cos", onehot("smax_b")), ("+ число cos>0.95", np.c_[onehot("smax_b"), onehot("n95_b")]),
                  ("+ тип ближайшего", np.c_[onehot("smax_b"), onehot("n95_b"), onehot("near_dup")]),
                  ("+ давность категории", np.c_[onehot("smax_b"), onehot("n95_b"), onehot("near_dup"), onehot("catf_b"), onehot("dep_b")])):
    res = []
    sc = np.zeros(len(D))
    for tr in (0, 1):
        l0, _ = fit_eval(design(np.zeros((len(D), 0))), tr)
        l1, s1 = fit_eval(design(extra), tr)
        res.append(l0 - l1)
        te = half != tr
        sc[te] = s1[te]
    fa, nd = ndcg_per_feed(D.fid.values, sc, D.y.values)
    fb, nb = ndcg_per_feed(D.fid.values, D.z.values, D.y.values)
    assert np.array_equal(fa, fb)
    dd = nd - nb
    day = D.groupby("fid").day.first().reindex(fa).values
    msg = f" NDCG {dd.mean():+.5f} ± {dd.std() / np.sqrt(len(dd)):.5f};"
    for dy in (16, 18):
        m = day == dy
        msg += f" д{dy} {dd[m].mean():+.5f} ± {dd[m].std() / np.sqrt(m.sum()):.5f};"
    print(f"post-hoc {nm:24s}: {np.mean(res):+.5f} нат/клик ({res[0]:+.5f} / {res[1]:+.5f});{msg}")
