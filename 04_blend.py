#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 4: бленд нескольких моделей.

Берёт из каждой папки runs\\<имя>:
  val:  oof_val.parquet (режим cv) или val_pred.parquet (режим train)
  test: submission.parquet
Скоры нормализуются внутри ленты (z-score), подбираются веса по NDCG на val
(координатный поиск по сетке), сохраняется blended submission.

Внимание: val_pred от режима train чуть оптимистичен (early stopping по val),
поэтому на val у train-моделей небольшое преимущество.

  python 04_blend.py --runs runs\\lgb_train,runs\\lgb_cv --data "D:\\avitoTech\\competition\\competition" --out runs\\blend1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import find_root, ndcg


def feed_z(feed, s):
    """z-score внутри ленты; строки должны быть отсортированы по feed."""
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(feed)]))
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    return (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)


def read_sorted(path, cols):
    t = pq.read_table(path, columns=cols)
    f = t.column("feed_id").to_numpy().astype(np.int64)
    i = t.column("item_id").to_numpy().astype(np.int64)
    o = np.lexsort((i, f))
    return {c: t.column(c).to_numpy()[o] for c in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="папки через запятую")
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    data = find_root(args.data)
    runs = []
    for r in args.runs.split(","):
        r = Path(r)
        has_val = (r / "oof_val.parquet").exists() or (r / "val_pred.parquet").exists()
        if has_val and (r / "submission.parquet").exists():
            runs.append(r)
        else:
            print(f"пропускаю {r}: нет предсказаний")
    if not runs:
        raise SystemExit("нет ни одного запуска")
    val, test = [], []
    ref = None
    for r in runs:
        vp = r / "oof_val.parquet" if (r / "oof_val.parquet").exists() else r / "val_pred.parquet"
        v = read_sorted(vp, ["feed_id", "item_id", "target", "score"])
        t = read_sorted(r / "submission.parquet", ["feed_id", "item_id", "score"])
        if ref is None:
            ref = (v, t)
        else:
            assert np.array_equal(ref[0]["item_id"], v["item_id"]) and np.array_equal(ref[1]["item_id"], t["item_id"])
        val.append(feed_z(v["feed_id"], v["score"].astype(np.float64)))
        test.append(feed_z(t["feed_id"], t["score"].astype(np.float64)))
        print(f"{r}: val NDCG = {ndcg(v['feed_id'], v['score'], v['target']):.5f}   ({vp.name})")
    fv, yv = ref[0]["feed_id"], ref[0]["target"]
    w = np.ones(len(runs))
    best = ndcg(fv, sum(wi * s for wi, s in zip(w, val)), yv)
    print(f"равные веса: {best:.5f}")
    grid = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]
    for _ in range(3):
        for k in range(len(runs)):
            for g in grid:
                w2 = w.copy()
                w2[k] = g
                if w2.sum() == 0:
                    continue
                sc = ndcg(fv, sum(wi * s for wi, s in zip(w2, val)), yv)
                if sc > best + 1e-6:
                    best, w = sc, w2
    w = w / w.sum()
    print("веса: " + ", ".join(f"{r.name}={wi:.2f}" for r, wi in zip(runs, w)) + f"   val NDCG = {best:.5f}")
    st = sum(wi * s for wi, s in zip(w, test)).astype(np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    sub = pa.table({"feed_id": pa.array(ref[1]["feed_id"].astype(np.int32)),
                    "item_id": pa.array(ref[1]["item_id"].astype(np.int32)), "score": pa.array(st)})
    sample = pq.read_table(data / "sample_submission.parquet", columns=["feed_id", "item_id"])
    assert sample.num_rows == sub.num_rows and np.isfinite(st).all()
    pq.write_table(sub, args.out / "submission.parquet")
    (args.out / "blend.json").write_text(json.dumps({"runs": [str(r) for r in runs], "weights": w.tolist(),
                                                     "val_ndcg": best}, indent=2))
    print(f"локальный экспорт: {args.out / 'submission.parquet'}")


if __name__ == "__main__":
    main()
