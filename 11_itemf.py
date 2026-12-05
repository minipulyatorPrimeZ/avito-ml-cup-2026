#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 11: таблица «товар -> f4, f5» (свойства самого товара: у одного товара в разных лентах
почти не меняются, std 0.05–0.07 против 0.6 у f1..f3) по всем показам кандидатами в TRAIN.
Нужна, чтобы дать сети f4/f5 для товаров ИСТОРИИ пользователя (у событий истории f-признаков нет) и сравнивать
кандидата с привычками человека. На val «-|f5 - средний f5 истории|» сам даёт NDCG 0.3072 (случайно 0.2887).
Только train: для val/test это прошлое; меток здесь нет — только свойства товаров.

Выход: D:\\avitoTech\\feats\\itemf.npz: f4, f5 (float16, по item_id), n (uint16, число показов).
  python 11_itemf.py --data "D:\\avitoTech\\competition\\competition" --out D:\\avitoTech\\feats\\itemf.npz
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import L, find_root, parts

T0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        print(f"{args.out} уже есть — пропускаю")
        return
    data = find_root(args.data)
    files = parts(data, "train")
    N = 111_400_000
    s4, s5, cnt = np.zeros(N), np.zeros(N), np.zeros(N)
    for c0 in range(0, len(files), 64):
        its, a4, a5 = [], [], []
        for f in files[c0:c0 + 64]:
            t = pq.read_table(f, columns=["item_id", "f4", "f5"])
            its.append(L(t.column("item_id")).flat().astype(np.int64))
            a4.append(L(t.column("f4")).flat().astype(np.float64))
            a5.append(L(t.column("f5")).flat().astype(np.float64))
        it = np.concatenate(its)
        assert it.max() < N
        s4 += np.bincount(it, weights=np.concatenate(a4), minlength=N)
        s5 += np.bincount(it, weights=np.concatenate(a5), minlength=N)
        cnt += np.bincount(it, minlength=N)
        print(f"[{time.time() - T0:6.0f}s] файлов {min(c0 + 64, len(files))}/{len(files)}", flush=True)
    known = cnt > 0
    f4 = np.where(known, s4 / np.maximum(cnt, 1), 0).astype(np.float16)
    f5 = np.where(known, s5 / np.maximum(cnt, 1), 0).astype(np.float16)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez(tmp, f4=f4, f5=f5, n=np.minimum(cnt, 65535).astype(np.uint16))
    os.replace(tmp, args.out)
    print(f"готово: {args.out}; товаров с f4/f5: {int(known.sum()):,}", flush=True)


if __name__ == "__main__":
    main()
