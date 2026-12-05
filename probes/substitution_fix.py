"""Поправка «вложенный логит» поверх сети: s' = s - lam * log(G_i), G_i — доля вероятности сети у группы похожих (cos > tau, та же категория, включая себя).
lam подбирается на половине пользователей val, проверка на другой. Если прирост заметен — строить в сети голову «сначала намерение, потом выбор»."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
meta = json.loads((DATA / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(DATA / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"])).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx", "target", "category_id"]) for f in parts(str(DATA), "val")])
fids, users = t.column("feed_id").to_numpy(), t.column("user_id").to_numpy()
days = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
items, eidx, ys, cats = (t.column(c).to_pylist() for c in ("item_id", "item_id__embedding_idx", "target", "category_id"))
half = ((users.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32) >> np.uint64(7)).astype(np.int64) & 1


def ndcg1(s, y):
    o = np.lexsort((y, -s))
    k = int(y.sum())
    if k == 0:
        return 1.0
    r = np.empty(len(s), np.int64)
    r[o] = np.arange(len(s))
    return float((y / np.log2(r + 2)).sum() / (1 / np.log2(np.arange(k) + 2)).sum())


for run in ("nn_pair12_s36", "nn_cv_e12s3", "eq_v8"):
    if run == "eq_v8":
        parts_ = ["nn_cv_e12s3", "nn_pair12_s36", "nn_cv_e12", "nn_cv_e16", "nn_pair24_e12", "nn_pair12_s33", "tr_stack5", "tr_stack5"]
    else:
        parts_ = [run]
    tabs = []
    for r_ in parts_:
        p = pq.read_table(Path(r"D:\avitoTech\competition\runs") / r_ / "val_pred.parquet").to_pandas()
        g = p.groupby("feed_id").score
        p["z"] = (p.score - g.transform("mean")) / (g.transform("std") + 1e-9)
        tabs.append(dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.z.values.tolist())))
    lams = (0, 0.1, 0.2, 0.3, 0.5, 0.8)
    res = {tau: {l: [] for l in lams} for tau in (0.9, 0.95)}
    meta_rows = []
    for r in range(len(fids)):
        it = items[r]
        y = np.array(ys[r], np.float64)
        s = np.array([sum(tb[(int(fids[r]), int(x))] for tb in tabs) for x in it]) / len(tabs)
        ei = np.array(eidx[r])
        X = np.where((ei >= 0)[:, None], E[np.maximum(ei, 0)], 0.0)
        C = X @ X.T
        cat = np.array(cats[r])
        same = cat[:, None] == cat[None, :]
        # температура: z-скор бленда ~ логит с масштабом; берём softmax(s * 1.5) как приближение вероятностей
        pr = np.exp(1.5 * (s - s.max()))
        pr /= pr.sum()
        for tau in res:
            nb = (C > tau) & same
            np.fill_diagonal(nb, True)
            G = nb.astype(np.float64) @ pr
            for l in lams:
                res[tau][l].append(ndcg1(1.5 * s - l * np.log(G + 1e-12), y))
        meta_rows.append((half[r], days[r]))
    hm = np.array(meta_rows)
    print(f"\n== {run} ==")
    for tau in res:
        A = {l: np.array(v) for l, v in res[tau].items()}
        for h in (0, 1):
            other = hm[:, 0] == 1 - h
            best = max(lams, key=lambda l: A[l][other].mean())
            m = hm[:, 0] == h
            d = A[best][m] - A[0][m]
            dd = hm[m, 1]
            print(f"tau {tau}, половина {h}: lam по другой половине = {best}; прирост {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} "
                  f"(д16 {d[dd == 16].mean():+.4f}, д18 {d[dd == 18].mean():+.4f})", flush=True)
        print(f"  кривая по всем: " + ", ".join(f"{l}: {(A[l] - A[0]).mean():+.4f}" for l in lams), flush=True)
