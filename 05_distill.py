#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 5: дистилляция боевого ранкера Авито.

В train ленты отсортированы боевым ранкером, поэтому позиция (pos) — это ещё и его
мнение о релевантности, построенное на признаках, которых у нас нет. Учим модель
предсказывать эту позицию по нашим признакам и отдаём предсказание как новый признак
для val/test (там исходный порядок перемешан и недоступен).

  prod_pred     — предсказанный процентиль позиции в ленте (0 = верх, 1 = низ)
  prod_pred_rk  — ранг prod_pred внутри ленты

Для строк train предсказания out-of-fold (2 фолда по лентам), для val/test — среднее.
Результат: <feats>/distill/<split>/<имена файлов>.parquet (подключается через --feats a,b,c).

  python 05_distill.py --feats D:\\avitoTech\\feats,D:\\avitoTech\\feats\\extra1 --out D:\\avitoTech\\feats\\distill
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
T = importlib.import_module("03_train")
from common import lgb_heartbeat, ndcg  # noqa: E402

log = T.log


def pct_target(feed, pos):
    """Процентиль позиции внутри ленты: 0 = самый верх."""
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    lens = np.diff(np.r_[start, len(feed)])
    out = np.empty(len(feed), np.float32)
    for a, n in zip(start, lens):
        r = np.empty(n)
        r[np.argsort(pos[a:a + n], kind="stable")] = np.arange(n)
        out[a:a + n] = r / max(n - 1, 1)
    return out


def feed_rank(feed, x):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    lens = np.diff(np.r_[start, len(feed)])
    out = np.empty(len(feed), np.float32)
    for a, n in zip(start, lens):
        r = np.empty(n)
        r[np.argsort(x[a:a + n], kind="stable")] = np.arange(n)
        out[a:a + n] = r / max(n - 1, 1)
    return out


def load_split(feats, split):
    """Таблица + длины по файлам (чтобы потом разрезать предсказания обратно по файлам)."""
    roots = [Path(x) for x in feats.split(",")]
    files = sorted((roots[0] / split).glob("*.parquet"))
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    t = T.load(feats, split)
    assert t.num_rows == sum(sizes)
    return t, files, sizes


def write_split(out, split, files, sizes, t, pred):
    feed = t.column("feed_id").to_numpy()
    rk = feed_rank(feed, pred)
    (out / split).mkdir(parents=True, exist_ok=True)
    a = 0
    for f, n in zip(files, sizes):
        tbl = pa.table({"feed_id": t.column("feed_id").slice(a, n), "item_id": t.column("item_id").slice(a, n),
                        "prod_pred": pa.array(pred[a:a + n].astype(np.float32)),
                        "prod_pred_rk": pa.array(rk[a:a + n])})
        tmp = out / split / (f.stem + ".tmp")
        pq.write_table(tbl, tmp, compression="zstd")
        os.replace(tmp, out / split / f.name)
        a += n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="папки признаков через запятую (как в 03_train.py)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--leaves", type=int, default=255)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--min-leaf", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tr, trf, trs = load_split(args.feats, "train")
    names = [n for n in T.feature_names(tr, False)]
    ftr = tr.column("feed_id").to_numpy()
    pos = np.nan_to_num(tr.column("pos").to_numpy(zero_copy_only=False), nan=0)
    y = pct_target(ftr, pos)
    X = T.matrix(tr, names)
    log(f"train: {len(X):,} строк, признаков {len(names)}")
    fold = (T.fold_of(ftr, 2))
    p = {"objective": "regression", "learning_rate": args.lr, "num_leaves": args.leaves,
         "min_data_in_leaf": args.min_leaf, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 10.0, "verbose": -1, "num_threads": args.threads}
    va, vaf, vas = load_split(args.feats, "val")
    te, tef, tes = load_split(args.feats, "test")
    Xva, Xte = T.matrix(va, names), T.matrix(te, names)
    oof = np.zeros(len(X), np.float32)
    pva = np.zeros(len(Xva))
    pte = np.zeros(len(Xte))
    for k in range(2):
        trm = fold != k
        # внутренний holdout 5% лент для early stopping
        hold = trm & (T.fold_of(ftr, 20) == 0)
        if hold.sum() == 0 or hold.sum() == trm.sum():   # на маленьких данных
            fe = np.unique(ftr[trm])
            hold = trm & np.isin(ftr, fe[: max(1, len(fe) // 20)])
        fit = trm & ~hold
        dtr = lgb.Dataset(X[fit], y[fit], feature_name=names,
                          categorical_feature=[c for c in T.CAT_COLS if c in names])
        dho = lgb.Dataset(X[hold], y[hold], reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=args.rounds, valid_sets=[dho],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200),
                                 lgb_heartbeat(log, f"дистилляция, фолд {k + 1}/2", 180)])
        oof[~trm] = m.predict(X[~trm], num_iteration=m.best_iteration)
        pva += m.predict(Xva, num_iteration=m.best_iteration) / 2
        pte += m.predict(Xte, num_iteration=m.best_iteration) / 2
        corr = np.corrcoef(oof[~trm], y[~trm])[0, 1]
        log(f"fold {k}: iter={m.best_iteration}, корреляция с настоящей позицией (OOF) = {corr:.4f}")
        if k == 0:
            T.report_importance(m, names, args.out)
    fva, yva = va.column("feed_id").to_numpy(), va.column("target").to_numpy()
    s1 = ndcg(fva, -pva, yva)
    s2 = ndcg(ftr, -oof, tr.column("target").to_numpy())
    log(f"NDCG по одному признаку -prod_pred: val = {s1:.5f}, train (OOF) = {s2:.5f}")
    write_split(args.out, "train", trf, trs, tr, oof)
    write_split(args.out, "val", vaf, vas, va, pva)
    write_split(args.out, "test", tef, tes, te, pte)
    # metrics.json пишется последним: его наличие = дистилляция завершена полностью
    (args.out / "metrics.json").write_text(json.dumps({"val_ndcg_single": s1, "train_ndcg_single": s2}, indent=2))
    log(f"готово: {args.out}")


if __name__ == "__main__":
    main()
