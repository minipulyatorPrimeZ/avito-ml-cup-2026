#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 7: где мы теряем качество. NDCG на val по сегментам для нескольких запусков.

Сегменты: длина ленты, длина истории, был ли пользователь в train, день (22 vs 24 сент. —
маленькая проверка "на другой день", как приват), тяжёлые пользователи.

  python 07_analyze.py --runs runs\\cv3_slow,runs\\tr2 --feats D:\\avitoTech\\feats,D:\\avitoTech\\feats\\extra1 ^
                       --data "D:\\avitoTech\\competition\\competition"
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import find_root, ndcg_per_feed, parts


def per_feed_meta(feats, data):
    roots = [Path(x) for x in feats.split(",")]
    cols = {}
    for f in sorted((roots[0] / "val").glob("*.parquet")):
        t = pq.read_table(f, columns=["feed_id", "user_id", "n_cand", "hist_len"])
        for c in t.column_names:
            cols.setdefault(c, []).append(t.column(c).to_numpy())
        if len(roots) > 1 and (roots[1] / "val" / f.name).exists():
            e = pq.read_table(roots[1] / "val" / f.name)
            if "user_n" in e.column_names:
                cols.setdefault("user_n", []).append(e.column("user_n").to_numpy())
    m = {k: np.concatenate(v) for k, v in cols.items()}
    feed = m["feed_id"]
    first = np.r_[True, feed[1:] != feed[:-1]]
    meta = {k: v[first] for k, v in m.items()}
    ts = {}
    for f in parts(data, "val"):
        t = pq.read_table(f, columns=["feed_id", "timestamp"])
        ts.update(zip(t.column("feed_id").to_numpy().tolist(), t.column("timestamp").to_numpy().tolist()))
    meta["day"] = np.array([time.gmtime(ts[x] + 3 * 3600).tm_mday for x in meta["feed_id"]])  # день по МСК
    u, c = np.unique(meta["user_id"], return_counts=True)
    meta["user_feeds"] = dict(zip(u, c))
    meta["user_feeds"] = np.array([meta["user_feeds"][x] for x in meta["user_id"]])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--data", default=".", type=Path)
    args = ap.parse_args()
    data = find_root(args.data)
    meta = per_feed_meta(args.feats, data)
    order = np.argsort(meta["feed_id"])
    fid_sorted = meta["feed_id"][order]

    def seg_index(feeds):
        return order[np.searchsorted(fid_sorted, feeds)]

    runs = []
    for r in args.runs.split(","):
        r = Path(r)
        if (r / "oof_val.parquet").exists() or (r / "val_pred.parquet").exists():
            runs.append(r)
        else:
            print(f"пропускаю {r}: нет предсказаний")
    res = {}
    for r in runs:
        p = r / "oof_val.parquet" if (r / "oof_val.parquet").exists() else r / "val_pred.parquet"
        t = pq.read_table(p)
        fe, val = ndcg_per_feed(t.column("feed_id").to_numpy(), t.column("score").to_numpy(),
                                t.column("target").to_numpy())
        res[r.name] = (fe, val)
    fe0 = res[runs[0].name][0]
    idx = seg_index(fe0)
    segs = {
        "все": np.ones(len(fe0), bool),
        "лента 5-19": (meta["n_cand"][idx] < 20),
        "лента 20-79": (meta["n_cand"][idx] >= 20) & (meta["n_cand"][idx] < 80),
        "лента 80-199": (meta["n_cand"][idx] >= 80) & (meta["n_cand"][idx] < 200),
        "лента 200+": (meta["n_cand"][idx] >= 200),
        "история 0-49": (meta["hist_len"][idx] < 50),
        "история 50-199": (meta["hist_len"][idx] >= 50) & (meta["hist_len"][idx] < 200),
        "история 200+": (meta["hist_len"][idx] >= 200),
        "тяжёлые (>10 лент)": meta["user_feeds"][idx] > 10,
    }
    if "user_n" in meta:
        segs["есть в train"] = meta["user_n"][idx] > 0
        segs["нет в train"] = meta["user_n"][idx] == 0
    for d in np.unique(meta["day"]):
        m = meta["day"][idx] == d
        if m.sum() > 50:
            segs[f"{d:02d} сентября"] = m
    head = f"{'сегмент':<20}{'лент':>7}  " + "".join(f"{r.name[:14]:>15}" for r in runs)
    print(head)
    print("-" * len(head))
    segs = {k: v for k, v in segs.items() if v.sum() > 0}
    for name, m in segs.items():
        line = f"{name:<20}{int(m.sum()):>7}  "
        for r in runs:
            fe, v = res[r.name]
            assert np.array_equal(fe, fe0), "у запусков разный набор лент"
            line += f"{v[m].mean():>15.5f}"
        print(line)
    if len(runs) > 1:
        print(f"\nразница {runs[1].name} - {runs[0].name} по сегментам (± ~2 SE):")
        a, b = res[runs[0].name][1], res[runs[1].name][1]
        for name, m in segs.items():
            d = b[m] - a[m]
            print(f"  {name:<20}{d.mean():+.5f}  ±{2 * d.std() / np.sqrt(max(m.sum(), 1)):.5f}")


if __name__ == "__main__":
    main()
