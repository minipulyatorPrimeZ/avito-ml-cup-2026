# -*- coding: utf-8 -*-
"""22.11: основание идеи A исследователя («голова без новых объявлений»). Портит ли голова ПОРЯДОК внутри холодных (или молодых по f4) кандидатов,
или только сдвигает вес между холодными и знакомыми? NDCG внутри подленты одного типа (только холодные / только знакомые кандидаты ленты; ленты,
где у типа есть позитив и >= 2 кандидата), парно A − B, кластер — пользователь.  Дальний val (cold = x2[:,2] == 0) и val2 q>0.9 (cold = x[:,2] == 0).
    python3.10 within_type.py far_imlp,far_imlp_s22 far_nohead
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition"); sys.path.insert(0, r"D:\avitoTech\tmp")
from common import parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
A = sys.argv[1].split(","); B = sys.argv[2].split(",")
F4_YOUNG = 0.1043


def side(root, split, key):
    out = []
    for f in parts(root, split):
        t = pq.read_table(f, columns=["feed_id", "user_id", "item_id", "f4"])
        off = t.column("item_id").combine_chunks().offsets.to_numpy(); ln = np.diff(off)
        cvd = Path(root) / "covis_nn" / split if ("val2" in root or "val3" in root) else Path(r"D:\avitoTech\feats\covis_nn") / split
        x = np.load(cvd / (Path(f).name + ".npz"))[key]
        out.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), ln), "user_id": np.repeat(t.column("user_id").to_numpy(), ln),
                                 "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(), "cold": x[:, 2] == 0,
                                 "young": t.column("f4").combine_chunks().flatten().to_numpy() <= F4_YOUNG}))
    return pd.concat(out).drop_duplicates(["feed_id", "item_id"])


def zblend(runs, fn):
    s = None
    for r in runs:
        t = pq.read_table(R / r / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
        g = t.groupby("feed_id").score
        z = ((t.score - g.transform("mean")) / (g.transform("std") + 1e-9)).values
        if s is None:
            base, s = t[["feed_id", "item_id", "target"]].copy(), z
        else:
            assert np.array_equal(t.item_id.values, base.item_id.values); s = s + z
    base["s"] = s
    return base


def ndcg_sub(df, col):
    """NDCG по подлентам (feed_id, тип); ничьи пессимистично"""
    d = df.sort_values(["feed_id", col, "target"], ascending=[True, False, True], kind="mergesort")
    d["r"] = d.groupby("feed_id").cumcount()
    d["dg"] = np.where(d.target > 0, 1.0 / np.log2(d.r + 2.0), 0.0)
    g = d.groupby("feed_id")
    npos = g.target.sum().astype(int); dcg = g.dg.sum()
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(1000) + 2.0))]
    return dcg / cum[npos.values]


def report(nm, fn, sd, qmask=None):
    a, b = zblend(A, fn), zblend(B, fn)
    a = a.merge(sd, on=["feed_id", "item_id"], how="left"); b = b.merge(sd[["feed_id", "item_id"]], on=["feed_id", "item_id"], how="left")
    a["sb"] = b.s.values
    if qmask is not None:
        a = a[qmask(a.feed_id.values)]
    print(f"== {nm}: A = {'+'.join(A)}, B = {'+'.join(B)}")
    for typ in ("cold", "young"):
        for val, lab in ((True, "только " + ("холодные" if typ == "cold" else "молодые f4")), (False, "только " + ("знакомые" if typ == "cold" else "не молодые"))):
            sub = a[a[typ] == val]
            st = sub.groupby("feed_id").agg(n=("target", "size"), p=("target", "sum"))
            ok = st.index[(st.n >= 2) & (st.p > 0)]
            sub = sub[sub.feed_id.isin(ok)]
            na = ndcg_sub(sub.rename(columns={"s": "key"}).assign(key=sub.s.values), "key")
            nb = ndcg_sub(sub.assign(key=sub.sb.values), "key")
            dd = (na - nb.reindex(na.index)).values
            u = sub.groupby("feed_id").user_id.first().reindex(na.index).values.astype(np.int64).copy()
            an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
            _, cl = np.unique(u, return_inverse=True); m = dd.mean(); r = np.bincount(cl, dd - m)
            print(f"  {lab:22s} подлент {len(dd):6d}  A {na.mean():.4f}  B {nb.mean():.4f}  A − B {m:+.4f} ± {np.sqrt((r ** 2).sum()) / len(dd):.4f}")


report("дальний val", "val_pred.parquet", side(r"D:\avitoTech\competition\competition", "val", "x2"))
m = np.load(r"D:\avitoTech\val2\meta.npz"); qq = pd.Series(m["q"], index=m["feed_id"])
report("val2 q>0.9", "val2_pred.parquet", side(r"D:\avitoTech\val2", "train", "x"), lambda f: qq.reindex(f).values > 0.9)
