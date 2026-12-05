#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 10: статистики товаров и пользователей из train по корзинам времени (для нейросети).

Чтобы сеть училась на тех же «прошлых» статистиках, что будут у test (test после train), считаем
отдельно по корзинам дней:  A = 06–10.09,  B = 11–14.09,  C = 17–19.09  (15–16.09 в train почти нет).
Строка train из корзины B получает статистики A, из C — A+B, из A — никаких; val/test — A+B+C.

Для каждой корзины и ключа (item_id, user_id):  n — показов, y — кликов, e — ожидаемых кликов
по позиции (сумма rate(pos) по показам; rate — доля позитивов на позиции во всём train).
Отношение (y + k) / (e + k) — CTR с поправкой на позицию.

Выход: D:\\avitoTech\\feats\\istats.npz (атомарно): item_{n,y,e}_{A,B,C}, user_{n,y,e}_{A,B,C}, rate, bounds.
  python 10_itemstats.py --data "D:\\avitoTech\\competition\\competition" --out D:\\avitoTech\\feats\\istats.npz
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import L, find_root, parts

# границы корзин в днях от 06.09 (МСК): [0,5) = 06–10, [5,9) = 11–14, [9,14) = 15–19
DAY0 = None
BUCKET_EDGES = [5, 9]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def day_of(ts):
    # МСК = UTC+3; день 0 = 2026-09-06
    return ((ts.astype(np.int64) + 3 * 3600) // 86400 - 20702).astype(np.int16)


def read_file(f):
    t = pq.read_table(f, columns=["timestamp", "user_id", "item_id", "pos", "target"])
    it = L(t.column("item_id"))
    n = it.lens()
    day = np.repeat(day_of(t.column("timestamp").to_numpy()), n)
    user = np.repeat(t.column("user_id").to_numpy(), n)
    pos = np.clip(L(t.column("pos")).flat().astype(np.int64), 0, 2047).astype(np.int16)
    y = L(t.column("target")).flat().astype(np.int8)
    return it.flat().astype(np.int32), user.astype(np.int32), day, pos, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heartbeat", type=int, default=180)
    args = ap.parse_args()
    if args.out.exists():
        log(f"{args.out} уже есть — пропускаю")
        return
    data = find_root(args.data)
    files = parts(data, "train")
    chunks = []
    t_last = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap(read_file, files, chunksize=4)):
            chunks.append(r)
            if time.time() - t_last > args.heartbeat or i + 1 == len(files):
                el = time.time() - T0
                log(f"прочитано файлов {i + 1}/{len(files)}, прошло {el / 60:.1f} мин, осталось ~{el / (i + 1) * (len(files) - i - 1) / 60:.0f} мин")
                t_last = time.time()
    item = np.concatenate([c[0] for c in chunks])
    user = np.concatenate([c[1] for c in chunks])
    day = np.concatenate([c[2] for c in chunks])
    pos = np.concatenate([c[3] for c in chunks])
    y = np.concatenate([c[4] for c in chunks]).astype(np.float64)
    del chunks
    log(f"строк: {len(item):,}; дни: {np.unique(day).tolist()}")
    cnt = np.bincount(pos, minlength=2048).astype(np.float64)
    pos_y = np.bincount(pos, weights=y, minlength=2048)
    # сглаживание хвоста: окно растёт с позицией
    rate = np.zeros(2048)
    cs_c, cs_y = np.r_[0, np.cumsum(cnt)], np.r_[0, np.cumsum(pos_y)]
    for p in range(2048):
        w = max(0, int(p * 0.1))
        a, b = max(0, p - w), min(2048, p + w + 1)
        rate[p] = (cs_y[b] - cs_y[a]) / max(cs_c[b] - cs_c[a], 1.0)
    e = rate[pos]
    bucket = np.digitize(day, BUCKET_EDGES).astype(np.int8)       # 0=A, 1=B, 2=C
    log("доля строк по корзинам A/B/C: " + " ".join(f"{(bucket == k).mean():.3f}" for k in range(3)))
    out = {"rate": rate.astype(np.float32), "bounds": np.array(BUCKET_EDGES)}
    ni, nu = int(item.max()) + 1, int(user.max()) + 1
    for k, name in enumerate("ABC"):
        m = bucket == k
        for key, arr, size in [("item", item, ni), ("user", user, nu)]:
            ids = arr[m]
            out[f"{key}_n_{name}"] = np.bincount(ids, minlength=size).astype(np.float32)
            out[f"{key}_y_{name}"] = np.bincount(ids, weights=y[m], minlength=size).astype(np.float32)
            out[f"{key}_e_{name}"] = np.bincount(ids, weights=e[m], minlength=size).astype(np.float32)
        log(f"корзина {name}: {int(m.sum()):,} показов, товаров {int((out[f'item_n_{name}'] > 0).sum()):,}, "
            f"пользователей {int((out[f'user_n_{name}'] > 0).sum()):,}")
    # user_id = 0 — анонимы: статистика по ним бессмысленна
    for name in "ABC":
        for s in "nye":
            out[f"user_{s}_{name}"][0] = 0
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, args.out)
    log(f"готово: {args.out}")


if __name__ == "__main__":
    main()
