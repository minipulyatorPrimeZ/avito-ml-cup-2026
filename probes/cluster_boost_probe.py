"""Клики одной ленты похожи друг на друга? Если да — пересортировка «подними похожих на вероятные позитивы» выиграет на длинных лентах (их больше в паблике/привате).
(1) val, ленты с 2+ кликами: cos(позитив, позитив) против cos(позитив, негатив) и негатив–негатив; в той же категории и в разных.
(2) Post-hoc поверх eq6: s'_i = s_i + β·Σ_{j≠i} w_j·cos(i, j), w = softmax(s/T) в ленте (ожидаемое сходство с вероятными позитивами),
    β подбор на одном дне, проверка на другом; по полосам длины ленты.
(3) Калибровка: факт/ожидание клика по квартилям этой величины (ожидание — softmax eq6 с глобальной температурой)."""
import json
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

D = Path(r"D:\avitoTech\competition\competition")
meta = json.loads((D / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(D / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(meta["shape"]).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
fr = []
for f in parts(str(D), "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "item_id__embedding_idx", "category_id"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    fr.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                            "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(),
                            "ei": t.column("item_id__embedding_idx").combine_chunks().flatten().to_numpy(),
                            "cat": t.column("category_id").combine_chunks().flatten().to_numpy()}))
c = pd.concat(fr, ignore_index=True).drop_duplicates(["feed_id", "item_id"])
EQ6 = ["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]
b = zrun(EQ6[0])[["feed_id", "item_id", "target"]].copy()
b["s"] = sum(zrun(r).z.values for r in EQ6) / len(EQ6)
b = b.merge(c, on=["feed_id", "item_id"], how="left")
assert b.ei.notna().all()
b = b.sort_values(["feed_id"]).reset_index(drop=True)
fid = b.feed_id.values
starts = np.r_[0, np.flatnonzero(np.diff(fid)) + 1, len(fid)]
y = (b.target.values > 0)
s = b.s.values
ei = b.ei.values.astype(np.int64)
cat = b.cat.values
pp, pn, nn_, pp_same, pn_same = [], [], [], [], []
T_GRID = [0.5, 1.0]
feat = {T: np.zeros(len(b)) for T in T_GRID}
for k in range(len(starts) - 1):
    a, z = starts[k], starts[k + 1]
    X = E[ei[a:z]]
    S = X @ X.T
    np.fill_diagonal(S, 0)
    yy = y[a:z]
    for T in T_GRID:
        w = np.exp((s[a:z] - s[a:z].max()) / T)
        w /= w.sum()
        feat[T][a:z] = (S @ w - 0 * w) / (1 - w + 1e-9)          # ожидаемое сходство с другими (без себя)
    if yy.sum() >= 2 and (~yy).sum() >= 2:
        P, N = np.flatnonzero(yy), np.flatnonzero(~yy)
        same = cat[a:z][:, None] == cat[a:z][None, :]
        iu = np.triu_indices(len(P), 1)
        pp.append(S[np.ix_(P, P)][iu].mean())
        pn.append(S[np.ix_(P, N)].mean())
        nn_.append(S[np.ix_(N, N)].mean())
        ms = same[np.ix_(P, P)][iu]
        if ms.any():
            pp_same.append(S[np.ix_(P, P)][iu][ms].mean())
        m2 = same[np.ix_(P, N)]
        if m2.any():
            pn_same.append(S[np.ix_(P, N)][m2].mean())
print(f"(1) лент с 2+ кликами: {len(pp)}; cos позитив–позитив {np.mean(pp):.3f}, позитив–негатив {np.mean(pn):.3f}, негатив–негатив {np.mean(nn_):.3f}; "
      f"в той же категории: позитив–позитив {np.mean(pp_same):.3f}, позитив–негатив {np.mean(pn_same):.3f}", flush=True)
f0, v0 = ndcg_per_feed(fid, s, b.target.values)
d0 = np.array([dmap[int(x)] for x in f0])
L = pd.Series(fid).groupby(fid).size().reindex(f0).values
for T in T_GRID:
    x = feat[T]
    xz = (x - pd.Series(x).groupby(fid).transform("mean").values) / (pd.Series(x).groupby(fid).transform("std").values + 1e-6)
    grid = [-0.2, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    tab = {bt: ndcg_per_feed(fid, s + bt * xz, b.target.values)[1] for bt in grid}
    out = []
    for tr, te in ((16, 18), (18, 16)):
        best = max(tab, key=lambda k_: tab[k_][d0 == tr].mean())
        dd = tab[best][d0 == te] - v0[d0 == te]
        out.append(f"β {best} на д{tr} → д{te} {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}")
    allb = max(tab, key=lambda k_: tab[k_].mean())
    dd = tab[allb] - v0
    bands = " ".join(f"L {lo}–{hi}: {dd[(L > lo) & (L <= hi)].mean():+.4f}" for lo, hi in ((0, 20), (20, 70), (70, 150), (150, 1000)))
    print(f"(2) T {T}: " + " | ".join(out) + f" | лучший β {allb} на всём val {dd.mean():+.4f} ({bands})", flush=True)
