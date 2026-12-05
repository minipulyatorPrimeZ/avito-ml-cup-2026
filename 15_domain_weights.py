#!/usr/bin/env python3
"""Веса лент train под распределение test (covariate shift): ячейки «длина истории x длина ленты»,
вес = доля ячейки в test / доля в train (обрезка [0.25, 4], среднее по train = 1). Val повторяет test (TV 0.012),
поэтому на val эффект честно проверяется. Меток не использует.
  python 15_domain_weights.py   ->   D:\\avitoTech\\feats\\dw.npz (h_bins, n_bins, w[h, n])"""
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import L, parts  # noqa: E402

DATA = r"D:\avitoTech\competition\competition"
OUT = Path(r"D:\avitoTech\feats\dw.npz")
H_BINS = np.array([0, 1, 21, 61, 121, 201, 256, 257])          # [0], [1,20], ..., [201,255], [256]
N_BINS = np.array([1, 31, 61, 101, 151, 100000])               # [1,30], [31,60], [61,100], [101,150], [151+]


def cells(split):
    h, n = [], []
    for f in parts(DATA, split):
        t = pq.read_table(f, columns=["item_id", "history__item_id"])
        h.append(np.minimum(L(t.column("history__item_id")).lens(), 256))
        n.append(L(t.column("item_id")).lens())
    h, n = np.concatenate(h), np.concatenate(n)
    hi = np.digitize(h, H_BINS) - 1
    ni = np.digitize(n, N_BINS) - 1
    c = np.zeros((len(H_BINS) - 1, len(N_BINS) - 1))
    np.add.at(c, (hi, ni), 1)
    return c / c.sum(), hi, ni


p_tr, hi, ni = cells("train")
p_te, _, _ = cells("test")
p_va, _, _ = cells("val")
w = np.clip(p_te / np.maximum(p_tr, 1e-9), 0.25, 4.0)
w = w / (w[hi, ni].mean())                                     # среднее по лентам train = 1
wf = w[hi, ni]
ess = wf.sum() ** 2 / (wf ** 2).sum() / len(wf)
tv = lambda a, b: 0.5 * np.abs(a - b).sum()
pw = np.zeros_like(p_tr)
np.add.at(pw, (hi, ni), wf)
pw /= pw.sum()
print("веса (строки — длина истории 0, 1-20, 21-60, 61-120, 121-200, 201-255, 256; столбцы — длина ленты <=30, -60, -100, -150, 151+):")
print(np.round(w, 2))
print(f"TV train->test {tv(p_tr, p_te):.3f}, после весов {tv(pw, p_te):.3f}; val->test {tv(p_va, p_te):.3f}; "
      f"эффективный объём train {ess:.3f}")
tmp = OUT.with_suffix(".tmp.npz")
np.savez(tmp, h_bins=H_BINS, n_bins=N_BINS, w=w.astype(np.float32))
os.replace(tmp, OUT)
print(f"-> {OUT}")
