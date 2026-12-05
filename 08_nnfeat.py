#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 8: скор нейросети (обученной ТОЛЬКО на train) как признак для бустинга на val.

Нейросеть не видела target val при обучении (val только для выбора чекпойнта), поэтому её скор —
обычный признак, как prod_pred из 05_distill: в cv-режиме 03_train.py его можно использовать
для всех фолдов без утечки.

Для каждого запуска runs\\<имя> (val_pred.parquet + submission.parquet) пишет
<out>/{val,test}/<те же имена файлов, что в feats>.parquet с колонками
feed_id, item_id, <p>, <p>_rk (ранг в ленте), <p>_z (z-score в ленте), где p = --prefix или nn_<имя>.

  python 08_nnfeat.py --runs runs\\nn_full --feats D:\\avitoTech\\feats --out D:\\avitoTech\\feats\\nn_full
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def in_feed(feed, s):
    """ранг (0..1) и z-score внутри ленты; строки ленты идут подряд."""
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    lens = np.diff(np.r_[start, len(feed)])
    gid = np.repeat(np.arange(len(start)), lens)
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    z = (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)
    o = np.lexsort((s, gid))
    rk = np.empty(len(s))
    rk[o] = np.arange(len(s)) - np.repeat(start, lens)
    rk = rk / np.maximum(lens[gid] - 1, 1)
    return rk.astype(np.float32), z.astype(np.float32)


def key(f, i):
    return f.astype(np.int64) * (1 << 31) + i.astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="папки запусков через запятую")
    ap.add_argument("--feats", required=True, type=Path, help="основная папка признаков (имена файлов и порядок строк)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--with-train", action="store_true",
                    help="и для train: из <run>/oof_train/*.parquet (сеть училась без этих файлов — out-of-fold)")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs.split(",")]
    splits = [("val", "val_pred.parquet"), ("test", "submission.parquet")]
    if args.with_train:
        splits = [("train", "oof_train")] + splits
    for split, fname in splits:
        preds = []
        for r in runs:
            if fname == "oof_train":
                t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "score"])
                                      for p in sorted((r / "oof_train").glob("*.parquet"))])
            else:
                t = pq.read_table(r / fname, columns=["feed_id", "item_id", "score"])
            k = key(t.column("feed_id").to_numpy(), t.column("item_id").to_numpy())
            o = np.argsort(k)
            k = k[o]
            assert (np.diff(k) > 0).all(), f"{r}: пары (feed_id, item_id) не уникальны"
            preds.append(("nn_" + r.name, k, t.column("score").to_numpy().astype(np.float64)[o]))
        files = sorted((args.feats / split).glob("*.parquet"))
        (args.out / split).mkdir(parents=True, exist_ok=True)
        total = 0
        for f in files:
            b = pq.read_table(f, columns=["feed_id", "item_id"])
            fe, it = b.column("feed_id").to_numpy(), b.column("item_id").to_numpy()
            kk = key(fe, it)
            cols = {"feed_id": b.column("feed_id"), "item_id": b.column("item_id")}
            for name, k, s in preds:
                j = np.searchsorted(k, kk)
                assert (j < len(k)).all() and (k[np.minimum(j, len(k) - 1)] == kk).all(), f"{name}: нет строк для {f.name}"
                v = s[j]
                rk, z = in_feed(fe, v)
                cols[name] = pa.array(v.astype(np.float32))
                cols[name + "_rk"] = pa.array(rk)
                cols[name + "_z"] = pa.array(z)
            tmp = args.out / split / (f.stem + ".tmp")
            pq.write_table(pa.table(cols), tmp, compression="zstd")
            os.replace(tmp, args.out / split / f.name)
            total += b.num_rows
        print(f"{split}: {len(files)} файлов, {total:,} строк -> {args.out / split}", flush=True)


if __name__ == "__main__":
    main()
