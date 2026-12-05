"""17.11: DropoutNet — улучшилось ли ПРЕДСТАВЛЕНИЕ или только сдвиг «холодные против знакомых»?
(1) NDCG внутри группы: ленты с холодным позитивом — ранжирование только среди холодных кандидатов ленты; со знакомым — только среди знакомых.
    Сдвиг между группами внутригрупповой порядок не меняет; рост внутри группы = лучшее различение.
(2) Выравнивание баланса: z + a·cold, a подбирается на чётных feed_id и проверяется на нечётных (и наоборот) — отдельно для A и B;
    сравниваются A и B после своей лучшей поправки."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
A = ["far_imlp_cfd", "far_imlp_cfd_s22"]
B = ["far_imlp", "far_imlp_s22"]


def cold_map(root, split, key):
    out = []
    for f in parts(root, split):
        t = pq.read_table(f, columns=["feed_id", "item_id"])
        it = t.column("item_id").combine_chunks()
        cvd = Path(root) / "covis_nn" / split if ("val2" in root or "val3" in root) else Path(r"D:\avitoTech\feats\covis_nn") / split
        x = np.load(cvd / (Path(f).name + ".npz"))[key]
        out.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(it.offsets.to_numpy())),
                                 "item_id": it.flatten().to_numpy(), "cold": x[:, 2] == 0}))
    return pd.concat(out).drop_duplicates(["feed_id", "item_id"])


def blend(runs, fn):
    ts = []
    for r in runs:
        t = pq.read_table(R / r / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
        g = t.groupby("feed_id").score
        t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
        ts.append(t)
    t = ts[0][["feed_id", "item_id", "target"]].copy()
    t["s"] = sum(x.z.values for x in ts) / len(ts)
    return t


def se(x):
    return f"{x.mean():+.4f} ± {x.std() / np.sqrt(len(x)):.4f}"


def report(nm, fn, cm, keep_feeds=None):
    a, b = blend(A, fn), blend(B, fn)
    assert np.array_equal(a.item_id.values, b.item_id.values)
    a = a.merge(cm, on=["feed_id", "item_id"], how="left")
    assert a.cold.notna().all()
    a["sb"] = b.s.values
    if keep_feeds is not None:
        a = a[a.feed_id.isin(keep_feeds)]
    pc = a[a.target > 0].groupby("feed_id").cold.mean()
    out = []
    for lab, grp, fsel in (("холодн. среди холодных", True, pc.index[pc.values == 1]), ("знаком. среди знакомых", False, pc.index[pc.values == 0])):
        sub = a[(a.cold == grp) & a.feed_id.isin(fsel)]
        fa, va = ndcg_per_feed(sub.feed_id.values, sub.s.values, sub.target.values)
        fb, vb = ndcg_per_feed(sub.feed_id.values, sub.sb.values, sub.target.values)
        out.append(f"{lab} {se(va - vb)} (ур. B {vb.mean():.4f}, {len(va)})")
    print(f"{nm:22s} " + " | ".join(out), flush=True)
    # выравнивание баланса групп: z + a·cold, подбор на половине лент
    fid, y, cold = a.feed_id.values, a.target.values, a.cold.values.astype(float)
    grid = np.round(np.arange(-0.4, 0.41, 0.05), 2)
    res = {}
    for col in ("s", "sb"):
        tab = {g: ndcg_per_feed(fid, a[col].values + g * cold, y) for g in grid}
        f0 = tab[0.0][0]
        par = (f0 % 2).astype(bool)
        best = {h: max(grid, key=lambda g: tab[g][1][par == h].mean()) for h in (0, 1)}
        v = np.where(par, tab[best[0]][1], tab[best[1]][1])  # нечётные — сдвиг, подобранный на чётных, и наоборот
        res[col] = (f0, v, best)
    d = res["s"][1] - res["sb"][1]
    d0 = ndcg_per_feed(fid, a.s.values, y)[1] - ndcg_per_feed(fid, a.sb.values, y)[1]
    print(f"{'':22s} все без сдвига {se(d0)}; после своего сдвига a·cold (вне подбора) {se(d)}; сдвиги A {res['s'][2]}, B {res['sb'][2]}", flush=True)


report("дальний val", "val_pred.parquet", cold_map(r"D:\avitoTech\competition\competition", "val", "x2"))
m = np.load(r"D:\avitoTech\val2\meta.npz")
report("val2 q>0.9", "val2_pred.parquet", cold_map(r"D:\avitoTech\val2", "train", "x"), keep_feeds=m["feed_id"][m["q"] > 0.9])
report("val3 (ленты ранкера)", "val2_pred_v3.parquet", cold_map(r"D:\avitoTech\val3", "train", "x"))
