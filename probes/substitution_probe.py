"""Проверка «деления клика между заменителями» (нарушение IIA у одного softmax).
Для каждого кандидата: масса похожих соседей M_i = доля вероятности сети (softmax по ленте), приходящаяся на кандидатов ленты с cos > tau к нему
(включая его самого), и число таких соседей. Если человек выбирает «сначала что нужно, потом лучший вариант», то товары в тесных группах
похожих будут ПЕРЕоценены одним softmax: факт/ожидание < 1 при большой массе соседей, > 1 у уникальных. Если ≈ 1 — сеть уже учитывает.
Ожидание = вероятность сети * число кликов в ленте. Сеть: nn_pair12_s36 (лучшая одиночная) и nn_cv_e12s3."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
meta = json.loads((DATA / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(DATA / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"])).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "item_id", "item_id__embedding_idx", "target", "category_id"]) for f in parts(str(DATA), "val")])
fids = t.column("feed_id").to_numpy()
items = t.column("item_id").to_pylist()
eidx = t.column("item_id__embedding_idx").to_pylist()
ys = t.column("target").to_pylist()
cats = t.column("category_id").to_pylist()

for run in ("nn_pair12_s36", "nn_cv_e12s3"):
    p = pq.read_table(Path(r"D:\avitoTech\competition\runs") / run / "val_pred.parquet").to_pandas()
    sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))
    rows = {0.9: [], 0.95: []}
    for r in range(len(fids)):
        it = items[r]
        ei = np.array(eidx[r])
        y = np.array(ys[r], np.float64)
        k = y.sum()
        if k == 0 or len(it) < 5:
            continue
        s = np.array([sc[(int(fids[r]), int(x))] for x in it], np.float64)
        pr = np.exp(s - s.max())
        pr /= pr.sum()
        X = np.where((ei >= 0)[:, None], E[np.maximum(ei, 0)], 0.0)
        C = X @ X.T
        cat = np.array(cats[r])
        same = cat[:, None] == cat[None, :]
        for tau in rows:
            nb = (C > tau) & same
            np.fill_diagonal(nb, True)
            mass = nb.astype(np.float64) @ pr - pr              # масса соседей БЕЗ себя
            cnt = nb.sum(1)
            rows[tau].append(np.stack([y, pr * k, mass, cnt, pr], 1))
    print(f"\n== {run} ==")
    for tau, lst in rows.items():
        A = np.concatenate(lst)
        y, ex, mass, cnt, pr = A.T
        print(f"tau {tau}: кандидатов {len(y):,}; соседей (кроме себя) > 0 у {np.mean(cnt > 1):.3f}")
        qs = np.quantile(pr, [0.5, 0.8, 0.95])
        pe = np.r_[0, qs, 1.01]
        for a, b in zip(pe[:-1], pe[1:]):
            mp = (pr >= a) & (pr < b)
            out = []
            for lo, hi in ((0, 1e-9), (1e-9, 0.01), (0.01, 0.05), (0.05, 1.01)):
                m = mp & (mass >= lo) & (mass < hi)
                if m.sum() > 3000 and ex[m].sum() > 30:
                    out.append(f"соседи [{lo:g},{hi:g}) {m.sum() / mp.sum():.2f}: {y[m].sum() / ex[m].sum():.3f} ± {np.sqrt(y[m].sum()) / ex[m].sum():.3f}")
            print(f"  своя вероятность [{a:.4f},{b:.4f}): " + "; ".join(out), flush=True)
        for nm, v, edges in (("число похожих в ленте", cnt, [1, 2, 3, 5, 10, 1000]),
                             ("доля вероятности у группы похожих", mass, [0, 0.01, 0.03, 0.1, 0.3, 1.01])):
            out = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (v >= lo) & (v < hi)
                if m.sum() > 2000 and ex[m].sum() > 20:
                    out.append(f"[{lo:g},{hi:g}) {m.mean():.3f}: {y[m].sum() / ex[m].sum():.3f} ± {np.sqrt(y[m].sum()) / ex[m].sum():.3f}")
            print(f"  {nm}: доля, факт/ожид — " + "; ".join(out), flush=True)
