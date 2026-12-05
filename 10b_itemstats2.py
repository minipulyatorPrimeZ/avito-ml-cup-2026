#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 10b: ещё два «прошлых» сигнала по корзинам времени (A = 06–10, B = 11–14, C = 15–19.09),
те же правила, что в 10_itemstats.py: строка train из B видит A, из C — A+B, val/test — A+B+C.

1) hist_{A,B,C}: сколько раз товар встречался в ИСТОРИЯХ лент корзины (события до этих лент — строго прошлое).
   На val товары «только из историй train» кликают в 1.25 раза чаще среднего.
2) ucat: пользователь × категория — показы n, клики y, ожидаемые клики e (поправка на позицию) по корзинам.
   Ключ = user_id * 128 + category_id (+128 смещение не нужно: category 0..53); хранится разреженно (отсортированные ключи).

Выход: D:\\avitoTech\\feats\\istats2.npz (атомарно). istats.npz не трогаем (его читают идущие обучения).
  python 10b_itemstats2.py --data "D:\\avitoTech\\competition\\competition" --out D:\\avitoTech\\feats\\istats2.npz
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import L, find_root, parts

T0 = time.time()
EDGES = [5, 9]


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def _bucket(t):
    day = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
    return np.digitize(day, EDGES).astype(np.int8)


def read_hist(f):
    t = pq.read_table(f, columns=["timestamp", "history__item_id"])
    h = L(t.column("history__item_id"))
    return h.flat().astype(np.int32), np.repeat(_bucket(t), h.lens())


def read_imp(f):
    t = pq.read_table(f, columns=["timestamp", "user_id", "category_id", "pos", "target"])
    cat = L(t.column("category_id"))
    n = cat.lens()
    user = np.repeat(t.column("user_id").to_numpy().astype(np.int64), n)
    key = user * 128 + cat.flat().astype(np.int64)
    pos = np.clip(L(t.column("pos")).flat().astype(np.int64), 0, 2047).astype(np.int16)
    y = L(t.column("target")).flat().astype(np.int8)
    return key, pos, y, np.repeat(_bucket(t), n)


def read_all(fn, files, workers):
    out, t_last = [], time.time()
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(fn, files, chunksize=4)):
            out.append(r)
            if time.time() - t_last > 120 or i + 1 == len(files):
                log(f"{fn.__name__}: прочитано {i + 1}/{len(files)}")
                t_last = time.time()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        log(f"{args.out} уже есть — пропускаю")
        return
    data = find_root(args.data)
    rate = np.load(Path(args.out).parent / "istats.npz")["rate"].astype(np.float64)
    files = parts(data, "train")
    out = {}
    # 1) популярность в историях по корзинам (отдельный проход — экономим память)
    chunks = read_all(read_hist, files, args.workers)
    hid = np.concatenate([c[0] for c in chunks])
    hb = np.concatenate([c[1] for c in chunks])
    del chunks
    ni = int(hid.max()) + 1
    for k, nm in enumerate("ABC"):
        m = hb == k
        out[f"hist_{nm}"] = np.bincount(hid[m], minlength=ni).astype(np.float32)
        log(f"истории корзины {nm}: событий {int(m.sum()):,}, товаров {int((out[f'hist_{nm}'] > 0).sum()):,}")
    out["hist_events"] = np.array([float((hb == k).sum()) for k in range(3)])
    del hid, hb
    # 2) пользователь x категория (второй проход)
    chunks = read_all(read_imp, files, args.workers)
    key = np.concatenate([c[0] for c in chunks])
    pos = np.concatenate([c[1] for c in chunks])
    y = np.concatenate([c[2] for c in chunks])
    bk = np.concatenate([c[3] for c in chunks])
    del chunks
    keep = key >= 128                    # user_id = 0 (анонимы) — не считаем
    key, pos, y, bk = key[keep], pos[keep], y[keep], bk[keep]
    del keep
    uk, inv = np.unique(key, return_inverse=True)
    del key
    log(f"пар пользователь x категория: {len(uk):,}")
    out["ucat_keys"] = uk
    for k, nm in enumerate("ABC"):
        m = bk == k
        im = inv[m]
        out[f"ucat_n_{nm}"] = np.bincount(im, minlength=len(uk)).astype(np.float32)
        out[f"ucat_y_{nm}"] = np.bincount(im, weights=y[m].astype(np.float64), minlength=len(uk)).astype(np.float32)
        out[f"ucat_e_{nm}"] = np.bincount(im, weights=rate[pos[m]], minlength=len(uk)).astype(np.float32)
        del m, im
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, args.out)
    log(f"готово: {args.out}")


if __name__ == "__main__":
    main()
