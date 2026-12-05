"""Любитель новинок? Доля «новых» товаров в истории пользователя (товар ни разу не показан в train: item_n_A+B+C == 0, istats.npz)
против перекоса холодных/знакомых кандидатов. Post-hoc поверх eq6_f32: z' = z + (a + b·(h − h̄))·cold, подбор (a, b) на одном дне, проверка на другом.
Плюс калибровка: факт/ожидание доли кликов по холодным в терцилях h (ожидание — softmax z-суммы с температурой, подобранной глобально)."""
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
st = np.load(r"D:\avitoTech\feats\istats.npz")
seen = (st["item_n_A"] + st["item_n_B"] + st["item_n_C"]) > 0
del st
fr, hrow = [], {}
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "history__item_id", "history__event_type", "history__event_source"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    cold = np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2].astype(np.float32) == 0
    fr.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                            "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(), "cold": cold}))
    hc = t.column("history__item_id").combine_chunks()
    ho = hc.offsets.to_numpy()
    hi = hc.flatten().to_numpy()
    et = t.column("history__event_type").combine_chunks().flatten().to_numpy()
    es = t.column("history__event_source").combine_chunks().flatten().to_numpy()
    new = ~seen[np.clip(hi, 0, len(seen) - 1)] | (hi >= len(seen))
    clk = (et == 1) & (es == 1)
    for r, fid in enumerate(t.column("feed_id").to_numpy()):
        a, b = ho[r], ho[r + 1]
        n = new[a:b]
        c = clk[a:b]
        hrow[int(fid)] = (n.mean() if b > a else np.nan, n[c].mean() if c.any() else np.nan, n[:20].mean() if b > a else np.nan)
cm = pd.concat(fr).groupby(["feed_id", "item_id"], as_index=False).cold.max()
EQ6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
b = zrun(EQ6[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in EQ6) / len(EQ6)
b = b.merge(cm, on=["feed_id", "item_id"], how="left")
H = pd.DataFrame.from_dict(hrow, orient="index", columns=["h_all", "h_clk", "h_20"])
fid = b.feed_id.values
cold = b.cold.values.astype(np.float64)
y = b.target.values
f0, v0 = ndcg_per_feed(fid, b.s.values, y)
day = np.array([dmap[int(x)] for x in f0])
print(f"eq6 {v0.mean():.5f}; доля новых в истории: все {H.h_all.mean():.3f}, среди кликов из ленты {H.h_clk.mean():.3f}, последние 20 {H.h_20.mean():.3f}", flush=True)
for col in ("h_all", "h_clk", "h_20"):
    h = H[col].reindex(fid).values
    h = np.where(np.isnan(h), np.nanmean(h), h)
    hc_ = h - np.nanmean(h)
    # терцили: доля кликов по холодным против доли холодных кандидатов
    hf = H[col].reindex(f0).values
    hf = np.where(np.isnan(hf), np.nanmean(hf), hf)
    q = np.quantile(hf, [1 / 3, 2 / 3])
    pos = b[b.target > 0]
    pc = pos.groupby("feed_id").cold.mean().reindex(f0).values
    cc = b.groupby("feed_id").cold.mean().reindex(f0).values
    terc = []
    for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 2)):
        m = (hf > lo) & (hf <= hi)
        terc.append(f"h {hf[m].mean():.2f}: хол. среди позитивов {np.nanmean(pc[m]):.3f} / среди кандидатов {cc[m].mean():.3f}")
    print(f"\n{col}: " + " | ".join(terc), flush=True)
    grid_a = [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1]
    grid_b = [-0.6, -0.3, 0.0, 0.3, 0.6, 1.0, 1.5]
    tab = {}
    for a_ in grid_a:
        for b_ in grid_b:
            _, v = ndcg_per_feed(fid, b.s.values + (a_ + b_ * hc_) * cold, y)
            tab[(a_, b_)] = v
    for tr, te in ((16, 18), (18, 16)):
        best = max(tab, key=lambda k: tab[k][day == tr].mean())
        d = tab[best][day == te] - v0[day == te]
        print(f"  подбор по дню {tr}: (a, b) = {best} → день {te}: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)
    bb = max(tab, key=lambda k: tab[k].mean())
    d = tab[bb] - v0
    print(f"  лучший по всему val (оптимистично) {bb}: {d.mean():+.4f}; только b (a = 0): " +
          " ".join(f"b {b_}: {(tab[(0.0, b_)] - v0).mean():+.4f}" for b_ in grid_b), flush=True)
