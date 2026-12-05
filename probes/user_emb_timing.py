"""Когда снят эмбеддинг пользователя ленты: до кликов в ней или после?
Соседние ленты A → B одного пользователя (train, промежуток ≤ 120 мин), в A есть клик по товару a, контроль c — некликнутый кандидат A.
Δклик = cos(u_B, a) − cos(u_A, a), Δконтроль = cos(u_B, c) − cos(u_A, c).
Снимок ДО кликов: u сдвигается к a только после клика → Δклик заметно > Δконтроль.
Снимок ПОСЛЕ кликов (u_A уже знает a): Δклик ≈ Δконтроль, а cos(u_A, a) − cos(u_A, c) велик."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = Path(r"D:\avitoTech\competition\competition")
rng = np.random.default_rng(0)
rows, U = [], []
for f in sorted(glob.glob(str(D / "train" / "impressions" / "*.parquet")))[:64]:
    t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "user_embedding", "item_id__embedding_idx", "target"])
    U.append(t.column("user_embedding").combine_chunks().flatten().to_numpy().reshape(-1, 128))
    ei = t.column("item_id__embedding_idx").combine_chunks()
    off = ei.offsets.to_numpy()
    e = ei.flatten().to_numpy()
    y = t.column("target").combine_chunks().flatten().to_numpy() > 0
    a_idx, c_idx = np.full(t.num_rows, -1, np.int64), np.full(t.num_rows, -1, np.int64)
    for r in range(t.num_rows):
        yy = y[off[r]:off[r + 1]]
        if yy.any() and (~yy).any():
            ee = e[off[r]:off[r + 1]]
            a_idx[r] = ee[np.flatnonzero(yy)[0]]
            c_idx[r] = ee[rng.choice(np.flatnonzero(~yy))]
    rows.append(pd.DataFrame({"feed_id": t.column("feed_id").to_numpy(), "ts": t.column("timestamp").to_numpy(),
                              "user_id": t.column("user_id").to_numpy(), "a": a_idx, "c": c_idx}))
d = pd.concat(rows, ignore_index=True)
Uall = np.concatenate(U).astype(np.float32)
d["ui"] = np.arange(len(d))
d = d[d.user_id != 0].sort_values(["user_id", "ts"])
d["nxt_ui"] = d.groupby("user_id").ui.shift(-1)
d["nxt_ts"] = d.groupby("user_id").ts.shift(-1)
p = d[(d.a >= 0) & d.nxt_ui.notna() & ((d.nxt_ts - d.ts) <= 7200) & ((d.nxt_ts - d.ts) > 0)].copy()
p = p.sample(min(len(p), 8000), random_state=0)
print(f"пар A → B: {len(p)}; промежуток медиана {((p.nxt_ts - p.ts) / 60).median():.0f} мин", flush=True)
meta = json.loads((D / "train" / "item_embeddings" / "data.meta").read_text())
E = np.memmap(D / "train" / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
need = np.unique(np.r_[p.a.values, p.c.values])
emb = {int(i): E[int(i)].astype(np.float32) for i in need}   # отсортированные индексы — чтение почти последовательное


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


res = []
for _, x in p.iterrows():
    uA, uB = Uall[int(x.ui)], Uall[int(x.nxt_ui)]
    a, c = emb[int(x.a)], emb[int(x.c)]
    res.append((cos(uA, a), cos(uB, a), cos(uA, c), cos(uB, c), (x.nxt_ts - x.ts) / 60))
r = np.array(res)
se = lambda v: v.std() / np.sqrt(len(v))  # noqa: E731
print(f"cos(u_A, a) {r[:, 0].mean():.4f}, cos(u_B, a) {r[:, 1].mean():.4f}, cos(u_A, c) {r[:, 2].mean():.4f}, cos(u_B, c) {r[:, 3].mean():.4f}")
dk, dc = r[:, 1] - r[:, 0], r[:, 3] - r[:, 2]
print(f"Δклик {dk.mean():+.4f} ± {se(dk):.4f}; Δконтроль {dc.mean():+.4f} ± {se(dc):.4f}; разность {np.mean(dk - dc):+.4f} ± {se(dk - dc):.4f}")
print(f"в A: cos(u_A, a) − cos(u_A, c) {np.mean(r[:, 0] - r[:, 2]):+.4f} ± {se(r[:, 0] - r[:, 2]):.4f}; в B: cos(u_B, a) − cos(u_B, c) {np.mean(r[:, 1] - r[:, 3]):+.4f}")
for lo, hi in ((0, 5), (5, 20), (20, 60), (60, 121)):
    m = (r[:, 4] > lo) & (r[:, 4] <= hi)
    print(f"  промежуток {lo}–{hi} мин (n {m.sum()}): Δклик − Δконтроль {np.mean(dk[m] - dc[m]):+.4f} ± {se(dk[m] - dc[m]):.4f}")
