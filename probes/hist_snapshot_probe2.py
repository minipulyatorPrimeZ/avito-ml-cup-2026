# -*- coding: utf-8 -*-
"""22.11 спринт: снимок истории и «дырки». Пары соседних лент одного пользователя (A раньше B, ≤ 3 сут) по всем 512 файлам train.
Выравниваем h_B с h_A (общий ключ — первые 10 событий A). Внутри выровненного блока ищем события h_B, которых нет в h_A («дырки»):
являются ли они кандидатами A (вычищены из истории A как кандидаты)? Каков клик A по таким кандидатам («кандидат был в прошлой истории»)?
    python3.10 hist_snapshot_probe2.py
"""
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(r"D:\avitoTech\competition\competition")
files = sorted(glob.glob(str(DATA / "train" / "impressions" / "*.parquet")))
rng = np.random.default_rng(0)
meta = []
for fi, f in enumerate(files):
    t = pq.read_table(f, columns=["user_id", "timestamp"])
    u = t.column("user_id").to_numpy(); s = t.column("timestamp").to_numpy()
    meta.append(np.c_[u, s, np.full(len(u), fi), np.arange(len(u))])
M = np.concatenate(meta)
M = M[M[:, 0] != 0]
o = np.lexsort((M[:, 1], M[:, 0])); M = M[o]
same = (M[1:, 0] == M[:-1, 0]) & (M[1:, 1] - M[:-1, 1] <= 3 * 86400)
pi = np.nonzero(same)[0]
pi = rng.choice(pi, min(4000, len(pi)), replace=False)
print(f"пар-кандидатов {same.sum():,}, берём {len(pi)}", flush=True)
need = defaultdict(list)
for p in pi:
    for r in (M[p], M[p + 1]):
        need[int(r[2])].append(int(r[3]))
rows = {}
for fi, idx in need.items():
    idx = sorted(set(idx))
    t = pq.read_table(files[fi], columns=["item_id", "target", "history__item_id", "history__event_type", "history__event_source"]).take(idx)
    ci = t.column("item_id").to_pylist(); tg = t.column("target").to_pylist(); hi = t.column("history__item_id").to_pylist()
    het = t.column("history__event_type").to_pylist(); hes = t.column("history__event_source").to_pylist()
    for j, r in enumerate(idx):
        rows[(fi, r)] = (ci[j], tg[j], hi[j][:256], het[j][:256], hes[j][:256])
print("прочитано", len(rows), flush=True)

st = defaultdict(int)
hole_click = [0, 0]      # [кликов, кандидатов] среди кандидатов A, найденных «дыркой» в блоке h_B
other_click = [0, 0]     # остальные кандидаты A
hole_types = defaultdict(int)
for p in pi:
    A = rows[(int(M[p, 2]), int(M[p, 3]))]; B = rows[(int(M[p + 1, 2]), int(M[p + 1, 3]))]
    ciA, tgA, hA, _, _ = A; _, _, hB, etB, esB = B
    if len(hA) < 15 or len(hB) < 15:
        continue
    st["пар"] += 1
    key = hA[:10]
    k = next((q for q in range(len(hB) - 9) if hB[q:q + 10] == key), None)
    if k is None:
        st["не выровнено"] += 1
        continue
    st["выровнено"] += 1
    candA = {x: y for x, y in zip(ciA, tgA)}
    # идём по блоку h_B[k:] и h_A параллельно; лишние события h_B = «дырки»
    i, j = k, 0
    holes = []
    while i < len(hB) and j < len(hA):
        if hB[i] == hA[j]:
            i += 1; j += 1
        else:
            holes.append(i); i += 1
            if len(holes) > 60:
                break
    if holes:
        st["пар с дырками"] += 1
    found = set()
    for h in holes:
        x = hB[h]
        st["дырок"] += 1
        if x in candA:
            st["дырка = кандидат A"] += 1
            hole_types[(etB[h], esB[h])] += 1
            found.add(x)
    for x, y in candA.items():
        if x in found:
            hole_click[0] += int(y); hole_click[1] += 1
        else:
            other_click[0] += int(y); other_click[1] += 1
    # клик A в новой части?
    for x, y in candA.items():
        if y:
            pos = [q for q, v in enumerate(hB) if v == x]
            st["клик A: в новой части h_B" if pos and pos[0] < k else ("клик A: в блоке" if pos else "клик A: нет в h_B")] += 1
print(dict(st))
print(f"CTR кандидатов A, найденных дыркой (были в истории до A): {hole_click[0]}/{hole_click[1]} = {hole_click[0] / max(hole_click[1], 1):.4f}; "
      f"остальные {other_click[0]}/{other_click[1]} = {other_click[0] / max(other_click[1], 1):.4f}")
print("типы событий дырок-кандидатов:", sorted(hole_types.items(), key=lambda z: -z[1])[:10])
