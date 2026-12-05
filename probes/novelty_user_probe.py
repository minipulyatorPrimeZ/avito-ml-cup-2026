"""17.11: склонность пользователя к новым объявлениям (после DropoutNet: внутри групп сеть различает холодные не хуже знакомых, проигрыш —
в споре «холодный позитив против знакомых кандидатов»). Видит ли сеть, что пользователь «охотник за новым»? У событий истории нет статистик
популярности — только эмбеддинг/категория/тип; сеть могла этого не выучить.
Признак u ленты: по последним до 30 кликам из ленты в истории (event_type 1, source 1) — средний log1p(показов товара в train, istat A+B+C) и доля
товаров без показов в train. Проверка на eq_L4, val (холодный кандидат = нет в covis P3):
  (1) доля лент с холодным позитивом по квинтилям u; (2) калибровка факт/ожидание холодных и знакомых по квинтилям u;
  (3) post-hoc s + a·cold·(u − ср.) — подбор на одном дне, проверка на другом."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
zrun, dmap = g["zrun"], g["dmap"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
CV = Path(r"D:\avitoTech\feats\covis_nn")
z = np.load(r"D:\avitoTech\feats\istats.npz")
itn = z["item_n_A"] + z["item_n_B"] + z["item_n_C"]
del z
print(f"istat: товаров с показами {np.mean(itn > 0):.3f}", flush=True)
fr, uf = [], []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "history__item_id", "history__event_type", "history__event_source"])
    it = t.column("item_id").combine_chunks()
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2] == 0
    fr.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(it.offsets.to_numpy())),
                            "item_id": it.flatten().to_numpy(), "cold": cold}))
    hi = t.column("history__item_id").to_pylist()
    he = t.column("history__event_type").to_pylist()
    hs = t.column("history__event_source").to_pylist()
    for fid, a, e, s in zip(t.column("feed_id").to_numpy(), hi, he, hs):
        a, e, s = np.asarray(a or [], np.int64), np.asarray(e or []), np.asarray(s or [])
        k = a[(e == 1) & (s == 1)][:30]
        k = k[(k >= 0) & (k < len(itn))]
        n = itn[k] if len(k) else np.zeros(0)
        uf.append((fid, len(k), np.log1p(n).mean() if len(k) else np.nan, (n == 0).mean() if len(k) else np.nan))
cm = pd.concat(fr).groupby(["feed_id", "item_id"], as_index=False).cold.max()
U = pd.DataFrame(uf, columns=["feed_id", "nk", "u_pop", "u_new"]).drop_duplicates("feed_id")
print(f"лент {len(U)}, с ≥ 3 кликами из ленты в истории {np.mean(U.nk >= 3):.3f}; u_pop ср {U.u_pop.mean():.2f}, u_new ср {U.u_new.mean():.3f}", flush=True)
L4 = ["nn_pair12_lead_s49", "nn_pair12_lead_s52", "nn_cv_lead_s50", "nn_cv_lead_s54"]
b = zrun(L4[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in L4) / len(L4)
b = b.merge(cm, on=["feed_id", "item_id"], how="left").merge(U, on="feed_id", how="left")
assert b.cold.notna().all()
b["y"] = (b.target > 0).astype(float)
fid, y = b.feed_id.values, b.target.values
k = b.groupby("feed_id").y.transform("sum").values


def expect(T):
    e = np.exp(b.s.values / T)
    return e / pd.Series(e).groupby(fid).transform("sum").values * k


T = min(np.linspace(0.3, 2.0, 35), key=lambda T: -np.sum(b.y.values * np.log(expect(T) / np.maximum(k, 1) + 1e-12)))
b["e"] = expect(T)
f0, v0 = ndcg_per_feed(fid, b.s.values, y)
day = np.array([dmap[int(x)] for x in f0])
pc = b[b.y > 0].groupby("feed_id").cold.mean()
for col in ("u_pop", "u_new"):
    ok = b[col].notna() & (b.nk >= 3)
    fq = U.set_index("feed_id")[col].where(U.set_index("feed_id").nk >= 3)
    qs = np.nanquantile(fq.values, [0.2, 0.4, 0.6, 0.8])
    print(f"\n{col} (ленты с ≥ 3 кликами в истории; квинтили {np.round(qs, 3)}):", flush=True)
    bins = np.digitize(b[col].values, qs)
    fb = np.digitize(fq.reindex(pc.index).values, qs)
    for q in range(5):
        m = ok.values & (bins == q)
        mc, mf = m & b.cold.values, m & ~b.cold.values
        ff = fq.reindex(pc.index).notna().values & (fb == q)
        print(f"  кв.{q + 1}: доля холодных кандидатов {b.cold.values[m].mean():.3f}, лент с холодным позитивом {np.mean(pc.values[ff] > 0):.3f}; "
              f"факт/ожид. холодные {b.y.values[mc].sum() / b.e.values[mc].sum():.3f}, знакомые {b.y.values[mf].sum() / b.e.values[mf].sum():.3f}", flush=True)
    uc = np.where(ok.values, b[col].values - np.nanmean(b[col].values[ok.values]), 0.0) * b.cold.values
    uc = uc / (uc.std() + 1e-9)
    tab = {a: ndcg_per_feed(fid, b.s.values + a * uc, y)[1] for a in (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3)}
    for tr, te in ((16, 18), (18, 16)):
        a = max(tab, key=lambda kk: tab[kk][day == tr].mean())
        d = tab[a][day == te] - v0[day == te]
        print(f"  post-hoc s + a·cold·u': подбор на д{tr} a={a} → д{te} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)
