#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 9: честная оценка бленда (вложенная CV по фолдам пользователей).

04_blend.py подбирает веса по всему val и там же их оценивает — оценка оптимистична.
Здесь для каждого фолда k (10 фолдов по user_id, как в PROTOCOL.md) веса подбираются на 9 других фолдах
и применяются к фолду k. Итог: OOF NDCG бленда + сравнение с равными весами.

  python 09_blend_cv.py --runs runs\\a,runs\\b,... --data "D:\\avitoTech\\competition\\competition"
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_root, ndcg, parts  # noqa: E402

spec = importlib.util.spec_from_file_location("blend", Path(__file__).resolve().parent / "04_blend.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

GRID = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]


def fold_of(user_id, k=10):
    u = np.asarray(user_id).astype(np.uint64)
    return (((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) % np.uint64(k)).astype(np.int64)


def search(Z, f, y):
    w = np.ones(len(Z))
    best = ndcg(f, sum(wi * z for wi, z in zip(w, Z)), y)
    for _ in range(3):
        for k in range(len(Z)):
            for g in GRID:
                w2 = w.copy()
                w2[k] = g
                if w2.sum() == 0:
                    continue
                sc = ndcg(f, sum(wi * z for wi, z in zip(w2, Z)), y)
                if sc > best + 1e-6:
                    best, w = sc, w2
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()
    data = find_root(args.data)
    runs = [Path(r) for r in args.runs.split(",")]
    Z, ref = [], None
    for r in runs:
        vp = r / "oof_val.parquet" if (r / "oof_val.parquet").exists() else r / "val_pred.parquet"
        v = B.read_sorted(vp, ["feed_id", "item_id", "target", "score"])
        if ref is None:
            ref = v
        assert np.array_equal(ref["item_id"], v["item_id"]) and np.array_equal(ref["feed_id"], v["feed_id"])
        Z.append(B.feed_z(v["feed_id"], v["score"].astype(np.float64)))
        print(f"{r}: val NDCG = {ndcg(v['feed_id'], v['score'], v['target']):.5f}", flush=True)
    f, y = ref["feed_id"], ref["target"]
    # пользователь каждой ленты
    meta = pa.concat_tables([pq.read_table(p, columns=["feed_id", "user_id"]) for p in parts(data, "val")])
    fu = dict(zip(meta.column("feed_id").to_numpy().tolist(), meta.column("user_id").to_numpy().tolist()))
    uf = fold_of(np.array([fu[x] for x in f.tolist()]), args.folds)
    oof = np.zeros(len(f))
    W = []
    for k in range(args.folds):
        tr, te = uf != k, uf == k
        w = search([z[tr] for z in Z], f[tr], y[tr])
        W.append(w)
        oof[te] = sum(wi * z[te] for wi, z in zip(w, Z))
    eq = sum(Z)
    print(f"равные веса:                 {ndcg(f, eq, y):.5f}")
    print(f"веса по всему val (оптимист): {ndcg(f, sum(wi * z for wi, z in zip(search(Z, f, y), Z)), y):.5f}")
    print(f"вложенная CV (честно):        {ndcg(f, oof, y):.5f}")
    W = np.array(W)
    print("веса по фолдам (среднее ± std): " + ", ".join(f"{r.name}={m:.2f}±{s:.2f}" for r, m, s in zip(runs, W.mean(0), W.std(0))))


if __name__ == "__main__":
    main()
