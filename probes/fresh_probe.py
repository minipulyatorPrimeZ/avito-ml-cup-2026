"""Свежесть сессии по эмбеддингу пользователя (идея Fable A2, п. 6). Эмбеддинг пересчитывается в реальном времени, в истории времени нет.
fresh = cos(u, среднее последних 5 событий) − cos(u, среднее событий 20–50): насколько пользователь «сдвинут» к последним действиям.
rec = cos(c, последние 5) − cos(c, события 20–50): кандидат ближе к свежим интересам или к старым.
Гипотеза: при свежей сессии кандидаты «под свежие интересы» кликают чаще, чем ожидает сеть.
Проверки поверх nn_pair12_s36: (1) калибровка факт/ожидание по корзинам rec в терцилях fresh; (2) поправка z(s) + b·z(rec)·fresh_z, b по половине пользователей."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = Path(r"D:\avitoTech\competition\competition")
meta = json.loads((D / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(D / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"])).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "user_embedding", "item_id", "item_id__embedding_idx",
                                                  "target", "history__item_id__embedding_idx"]) for f in parts(str(D), "val")])
p = pq.read_table(r"D:\avitoTech\competition\runs\nn_pair12_s36\val_pred.parquet").to_pandas()
sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))


def mean_emb(idx):
    idx = np.asarray(idx)
    idx = idx[idx >= 0]
    if len(idx) == 0:
        return None
    v = E[idx].mean(0)
    return v / (np.linalg.norm(v) + 1e-6)


rows = []
for fid, u, ts, ue, items, ce, y, he in zip(*(t.column(c).to_pylist() for c in t.column_names)):
    he = he or []
    a, b = mean_emb(he[:5]), mean_emb(he[20:50])
    if a is None or b is None:
        continue
    un = np.asarray(ue, np.float32)
    un /= np.linalg.norm(un) + 1e-6
    fresh = float(un @ a - un @ b)
    ce = np.asarray(ce)
    C = np.where((ce >= 0)[:, None], E[np.maximum(ce, 0)], 0.0)
    rec = C @ a - C @ b
    s = np.array([sc[(fid, x)] for x in items])
    half = ((u * 2654435761) % 2 ** 32 >> 7) & 1
    rows.append((fid, fresh, rec, s, np.asarray(y, np.float64), half, (ts + 3 * 3600) // 86400 - 20702))
print("лент с историей ≥ 21 события:", len(rows))
fr = np.array([r[1] for r in rows])
q = np.quantile(fr, [1 / 3, 2 / 3])
# (1) калибровка: ожидание = softmax(s) * число кликов
for k, (lo, hi) in enumerate(((-9, q[0]), (q[0], q[1]), (q[1], 9))):
    R, Y, X = [], [], []
    for _, f, rec, s, y, _, _ in rows:
        if lo <= f < hi and y.sum() > 0:
            pr = np.exp(s - s.max())
            pr /= pr.sum()
            R.append(rec)
            Y.append(y)
            X.append(pr * y.sum())
    R, Y, X = map(np.concatenate, (R, Y, X))
    qq = np.quantile(R, [0.25, 0.5, 0.75])
    out = []
    for a_, b_ in zip(np.r_[-9, qq], np.r_[qq, 9]):
        m = (R >= a_) & (R < b_)
        out.append(f"{Y[m].sum() / X[m].sum():.3f}±{np.sqrt(Y[m].sum()) / X[m].sum():.3f}")
    print(f"свежесть терциль {k + 1}: факт/ожид. по квартилям rec (к старым → к свежим интересам): " + ", ".join(out), flush=True)


# (2) поправка поверх сети
def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


frz = (fr - fr.mean()) / fr.std()
for form in ("rec", "rec*fresh"):
    res = {}
    for bcoef in (-0.1, -0.05, 0.05, 0.1, 0.2):
        v = []
        for (fid, f, rec, s, y, h, d), fz in zip(rows, frz):
            if y.sum() == 0:
                continue
            adj = zs(rec) * (fz if form == "rec*fresh" else 1.0)
            n1 = ndcg_per_feed(np.zeros(len(s)), zs(s) + bcoef * adj, y)[1][0]
            n0 = ndcg_per_feed(np.zeros(len(s)), zs(s), y)[1][0]
            v.append((n1 - n0, h, d))
        res[bcoef] = np.array(v)
    for h in (0, 1):
        best = max(res, key=lambda bb: res[bb][res[bb][:, 1] != h, 0].mean())
        dd = res[best][res[best][:, 1] == h]
        print(f"{form}: половина {h}, b по другой = {best}: {dd[:, 0].mean():+.4f} ± {dd[:, 0].std() / np.sqrt(len(dd)):.4f} "
              f"(д16 {dd[dd[:, 2] == 16, 0].mean():+.4f}, д18 {dd[dd[:, 2] == 18, 0].mean():+.4f})", flush=True)
