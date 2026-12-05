"""17.11: холодные товары в eq_L4 (сети с каналом, val «свой день» ≈ 29.09). Холодный = нет в covis-индексе P3 (x3[:,2]==0).
(1) ленты по типу позитива; (2) калибровка факт/ожидание для холодных и знакомых (ожидание — softmax z-суммы с глобальной температурой), по возрасту f4 и f5;
(3) post-hoc сдвиги z + a·cold + b·cold·(f4 − ср.) — подбор на одном дне, проверка на другом."""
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
fr = []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "f4", "f5"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2].astype(np.float32) == 0
    fr.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                            "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(), "cold": cold,
                            "f4": t.column("f4").combine_chunks().flatten().to_numpy(), "f5": t.column("f5").combine_chunks().flatten().to_numpy()}))
cm = pd.concat(fr).groupby(["feed_id", "item_id"], as_index=False).agg(cold=("cold", "max"), f4=("f4", "mean"), f5=("f5", "mean"))
L4 = ["nn_pair12_lead_s49", "nn_pair12_lead_s52", "nn_cv_lead_s50", "nn_cv_lead_s54"]
b = zrun(L4[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in L4) / len(L4)
b = b.merge(cm, on=["feed_id", "item_id"], how="left")
assert b.cold.notna().all()
b["y"] = (b.target > 0).astype(float)
fid, y = b.feed_id.values, b.target.values
f0, v0 = ndcg_per_feed(fid, b.s.values, y)
nd = pd.Series(v0, index=f0)
day = np.array([dmap[int(x)] for x in f0])
pc = b[b.y > 0].groupby("feed_id").cold.mean().reindex(f0)
print(f"eq_L4 val {nd.mean():.5f}; ленты: позитив только знакомый {nd[pc.values == 0].mean():.4f} ({np.mean(pc.values == 0):.2f}), "
      f"только холодный {nd[pc.values == 1].mean():.4f} ({np.mean(pc.values == 1):.2f}), смешанные {nd[(pc.values > 0) & (pc.values < 1)].mean():.4f}", flush=True)
# калибровка: температура T, при которой сумма ожиданий = сумме кликов по лентам (лента нормирована на число кликов)
g_ = b.groupby("feed_id")
k = g_.y.transform("sum").values


def expect(T):
    e = np.exp(b.s.values / T)
    return e / pd.Series(e).groupby(fid).transform("sum").values * k


best = min(np.linspace(0.3, 2.0, 35), key=lambda T: -np.sum(b.y.values * np.log(expect(T) / k + 1e-12)))
b["e"] = expect(best)
print(f"температура {best:.2f}", flush=True)
for nm, m in (("знакомые", ~b.cold), ("холодные", b.cold)):
    print(f"  {nm:9s} кандидатов {m.mean():.3f}, кликов {b.y[m].sum():.0f}, факт/ожидание {b.y[m].sum() / b.e[m].sum():.3f}", flush=True)
for col in ("f4", "f5"):
    q = np.quantile(b[col][b.cold], [0.25, 0.5, 0.75])
    out = []
    for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], q[2]), (q[2], 2)):
        m = b.cold & (b[col] > lo) & (b[col] <= hi)
        out.append(f"{b[col][m].mean():.2f}: {b.y[m].sum() / b.e[m].sum():.3f}")
    print(f"  холодные по квартилям {col} (ср.: факт/ожид.): " + " | ".join(out), flush=True)
    out = []
    q2 = np.quantile(b[col][~b.cold], [0.25, 0.5, 0.75])
    for lo, hi in ((-1, q2[0]), (q2[0], q2[1]), (q2[1], q2[2]), (q2[2], 2)):
        m = ~b.cold & (b[col] > lo) & (b[col] <= hi)
        out.append(f"{b[col][m].mean():.2f}: {b.y[m].sum() / b.e[m].sum():.3f}")
    print(f"  знакомые по квартилям {col}:                 " + " | ".join(out), flush=True)
# post-hoc
cold = b.cold.values.astype(float)
f4c = (b.f4 - b.f4[b.cold].mean()).values * cold
tab = {}
for a in (-0.2, -0.1, 0.0, 0.1, 0.2):
    for bb in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tab[(a, bb)] = ndcg_per_feed(fid, b.s.values + a * cold + bb * f4c, y)[1]
for tr, te in ((16, 18), (18, 16)):
    bst = max(tab, key=lambda kk: tab[kk][day == tr].mean())
    d = tab[bst][day == te] - v0[day == te]
    print(f"  сдвиг a·cold + b·cold·(f4 − ср.): подбор на д{tr} {bst} → д{te} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)
