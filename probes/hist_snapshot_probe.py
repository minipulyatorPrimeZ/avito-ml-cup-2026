# -*- coding: utf-8 -*-
"""22.11 спринт «топ-1 паблика»: когда снята история ленты? Пары соседних лент одного пользователя в train (A раньше B).
Если история A снята в момент показа, то история B = (новые события после A) + история A (со сдвигом, обрезка до 256).
Ищем выравнивание: k = смещение, при котором h_B[k:] совпадает с началом h_A. Затем:
  - есть ли клик X ленты A в h_B и где: до k (после снимка A — норма) или внутри блока h_A (тогда снимок A сделан ПОСЛЕ клика и X вычищен как кандидат);
  - совпадает ли h_B[k:] с h_A точно или с «дырками» (вычищенные товары).
    python3.10 hist_snapshot_probe.py
"""
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(r"D:\avitoTech\competition\competition")
files = sorted(glob.glob(str(DATA / "train" / "impressions" / "*.parquet")))[:3]
stats = dict(pairs=0, aligned=0, exact=0, holes=0, x_in_new=0, x_in_block=0, x_absent=0, k0=0, cand_in_block=0, cand_tot=0)
ks = []
examples = []
for f in files:
    t = pq.read_table(f, columns=["user_id", "timestamp", "item_id", "target", "history__item_id", "history__event_type", "history__event_source"])
    uid = t.column("user_id").to_numpy(); ts = t.column("timestamp").to_numpy()
    ci = t.column("item_id").to_pylist(); tg = t.column("target").to_pylist(); hi = t.column("history__item_id").to_pylist()
    het = t.column("history__event_type").to_pylist(); hes = t.column("history__event_source").to_pylist()
    o = np.lexsort((ts, uid))
    for a, b in zip(o[:-1], o[1:]):
        if uid[a] != uid[b] or uid[a] == 0 or ts[b] - ts[a] > 3 * 86400:
            continue
        hA, hB = hi[a][:256], hi[b][:256]
        if len(hA) < 20 or len(hB) < 20:
            continue
        stats["pairs"] += 1
        # выравнивание: ищем k, при котором h_B[k:k+m] == h_A[:m] (m = 10 первых событий A)
        m = 10
        key = hA[:m]
        k_found = None
        for k in range(0, len(hB) - m + 1):
            if hB[k:k + m] == key:
                k_found = k
                break
        X = [ci[a][j] for j in range(len(ci[a])) if tg[a][j]]
        if k_found is None:
            # возможно, в начало h_A попали вычищенные товары: пробуем более короткий ключ от событий 3..8
            continue
        stats["aligned"] += 1
        ks.append(k_found)
        if k_found == 0:
            stats["k0"] += 1
        blk = hB[k_found:]
        n_cmp = min(len(blk), len(hA))
        if blk[:n_cmp] == hA[:n_cmp]:
            stats["exact"] += 1
        else:
            stats["holes"] += 1
        candA = set(ci[a])
        stats["cand_tot"] += 1
        if any(x in candA for x in blk[:len(hA) + 5]):
            stats["cand_in_block"] += 1
        for x in X:
            pos = [p for p, v in enumerate(hB) if v == x]
            if not pos:
                stats["x_absent"] += 1
            elif pos[0] < k_found:
                stats["x_in_new"] += 1
            else:
                stats["x_in_block"] += 1
                if len(examples) < 5:
                    examples.append((uid[a], int(ts[b] - ts[a]), k_found, pos[0], hB[max(0, pos[0] - 3):pos[0] + 4], hA[max(0, pos[0] - k_found - 3):pos[0] - k_found + 4]))
    print(Path(f).name[:10], stats, flush=True)
ks = np.array(ks)
print(f"смещение k: медиана {np.median(ks):.0f}, доля k=0 {np.mean(ks == 0):.3f}, квантили {np.percentile(ks, [10, 25, 50, 75, 90]).tolist()}")
for e in examples:
    print("пример:", e)
