#!/usr/bin/env python3
"""Словарь частых товаров для обучаемых эмбеддингов id (nn_rank.py --idemb): товары, у которых в train
(кандидаты, все корзины A+B+C из 10_itemstats.py) не меньше K показов. Остальные товары -> индекс 0 (общий нулевой вектор).
  python 12_idvocab.py --min-n 20   ->   D:\\avitoTech\\feats\\idvocab.npz (ids: отсортированные item_id)"""
import argparse
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--istat", default=r"D:\avitoTech\feats\istats.npz")
ap.add_argument("--min-n", type=int, default=20)
ap.add_argument("--out", default=r"D:\avitoTech\feats\idvocab.npz")
a = ap.parse_args()
z = np.load(a.istat)
n = z["item_n_A"].astype(np.float64) + z["item_n_B"] + z["item_n_C"]
print(f"товаров с показами в train: {(n > 0).sum():,}")
for k in [5, 10, 20, 50, 100]:
    print(f"  показов >= {k:3d}: {(n >= k).sum():>10,} товаров, их доля показов {n[n >= k].sum() / n.sum():.3f}")
ids = np.flatnonzero(n >= a.min_n).astype(np.int64)
tmp = Path(a.out).with_suffix(".tmp.npz")
np.savez(tmp, ids=ids, min_n=np.array([a.min_n]))
os.replace(tmp, a.out)
print(f"словарь: {len(ids):,} товаров (показов >= {a.min_n}) -> {a.out}")
