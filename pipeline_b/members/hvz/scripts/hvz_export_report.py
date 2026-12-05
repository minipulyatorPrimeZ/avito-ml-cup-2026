"""g152 · дополняет export_report.json (fedos_export.py) полями формата hivaze46 (Глеб) и пишет release_eval.json.

    python hvz_export_report.py --out-dir <выгрузка> --eval-feeds eval_feeds_10791.txt     (в окружении hivaze, AVITO_PATHS)

Для каждого *__val.parquet выгрузки: val_ndcg_all — NDCG по всем 14 423 лентам (их метрика, сверка с val_ndcg
fedos_export ±1e-12); val_ndcg_eval — по 10 791 лентам нашего EVAL (LASTVAL & ~_es из probe21, список в файле);
val_ndcg = val_ndcg_eval, как в выгрузке hivaze46 s951. team_ndcg — независимый расчёт на polars (сортировка
score↓, ничьи — негативы выше, лента без кликов = 1), должен совпасть с их метрикой ±1e-9.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker.data.flatten import feed_offsets, read_feeds, read_flat, rows_of_feeds
from avito_ranker.metrics import ndcg

EVAL_FEEDS, VAL_FEEDS = 10_791, 14_423


def team_ndcg(feed: np.ndarray, score: np.ndarray, target: np.ndarray) -> float:
    """Независимая полная NDCG: позиции по (score↓, target↑) в ленте, gain=target, discount=1/log2(pos+2)."""
    df = pl.DataFrame({"f": feed, "s": score.astype(np.float64), "y": target.astype(np.float64)})
    df = df.sort(["f", "s", "y"], descending=[False, True, False])
    df = df.with_columns(pos=pl.int_range(pl.len()).over("f"))
    df = df.with_columns(disc=1.0 / (pl.col("pos").cast(pl.Float64) + 2.0).log(2))
    df = df.with_columns(ideal=(pl.col("pos") < pl.col("y").sum().over("f")).cast(pl.Float64))
    g = df.group_by("f").agg(dcg=(pl.col("y") * pl.col("disc")).sum(), idcg=(pl.col("ideal") * pl.col("disc")).sum())
    per = g.select(pl.when(pl.col("idcg") > 0).then(pl.col("dcg") / pl.col("idcg")).otherwise(1.0)).to_series()
    return float(per.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eval-feeds", type=Path, required=True)
    a = ap.parse_args()

    report_file = a.out_dir / "export_report.json"
    report = json.loads(report_file.read_text())
    feeds = read_feeds("val")
    sizes = feeds["M"].to_numpy().astype(np.int64)
    offsets = feeds["cand_off"].to_numpy().astype(np.int64)
    feed_ids = feeds["feed_id"].to_numpy().astype(np.int64)
    y = np.asarray(read_flat("val", "cand_target", mmap=False)).astype(np.float64)
    eval_ids = np.array([int(x) for x in a.eval_feeds.read_text().split()], dtype=np.int64)
    if len(eval_ids) != EVAL_FEEDS or len(np.unique(eval_ids)) != EVAL_FEEDS or len(feed_ids) != VAL_FEEDS:
        raise ValueError(f"EVAL {len(eval_ids)} лент (нужно {EVAL_FEEDS}), val {len(feed_ids)}")
    ev = np.isin(feed_ids, eval_ids)
    if ev.sum() != EVAL_FEEDS:
        raise ValueError(f"в val найдено {ev.sum()} лент EVAL из {EVAL_FEEDS}")
    rows = rows_of_feeds(offsets[ev], sizes[ev])
    flat_feed = np.repeat(feed_ids, sizes)

    report.setdefault("val_ndcg_all", {})
    report.setdefault("val_ndcg_eval", {})
    release = {}
    for name in sorted(report["files"]):
        if not name.endswith("__val.parquet"):
            continue
        frame = pl.read_parquet(a.out_dir / name)
        if not np.array_equal(frame["feed_id"].to_numpy().astype(np.int64), flat_feed):
            raise ValueError(f"{name}: строки не в плоском порядке val")
        score = frame["score"].to_numpy().astype(np.float64)
        nd_all = ndcg(score, y, offsets, sizes)
        nd_eval = ndcg(score[rows], y[rows], feed_offsets(sizes[ev]), sizes[ev])
        nd_team = team_ndcg(flat_feed[rows], score[rows], y[rows])
        if abs(nd_all - report["val_ndcg"][name]) > 1e-12:
            raise ValueError(f"{name}: NDCG всех val {nd_all} ≠ fedos_export {report['val_ndcg'][name]}")
        if abs(nd_team - nd_eval) > 1e-9:
            raise ValueError(f"{name}: независимая NDCG EVAL {nd_team} ≠ их метрика {nd_eval}")
        report["val_ndcg_all"][name] = nd_all
        report["val_ndcg_eval"][name] = nd_eval
        report["val_ndcg"][name] = nd_eval
        release[name] = {"hivaze_ndcg": nd_eval, "team_ndcg": nd_team, "val_ndcg_all": nd_all, "val_ndcg_eval": nd_eval,
                         "val_feeds": VAL_FEEDS, "eval_feeds": int(ev.sum()), "eval_candidates": int(len(rows))}
        print(f"[g152] {name}: NDCG все val {nd_all:.6f}, EVAL {nd_eval:.6f} (независимо {nd_team:.6f})", flush=True)
    report["val_ndcg_note"] = "val_ndcg = val_ndcg_eval (10 791 лент EVAL), как в выгрузке hivaze46; все 14 423 — val_ndcg_all"
    tmp = report_file.with_name(report_file.name + ".part")
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, report_file)
    (a.out_dir / "release_eval.json").write_text(json.dumps(release, indent=1))


if __name__ == "__main__":
    main()
