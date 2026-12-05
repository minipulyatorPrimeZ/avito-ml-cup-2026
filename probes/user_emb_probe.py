"""Эмбеддинг пользователя: снимок на ленту (пересчитан к моменту показа) или один на пользователя?
(1) train: у пользователей с 2+ лентами — доля пар лент с побайтно одинаковым эмбеддингом; по разнице дней.
(2) train → val/test: тот же пользователь — совпадает ли эмбеддинг между частями.
Если эмбеддинг один на весь период и снят ПОСЛЕ лент — он может знать будущие клики (проверка — следующий шаг)."""
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = r"D:\avitoTech\competition\competition"


def load(split, files):
    rows, embs = [], []
    for f in files:
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "user_embedding"])
        e = t.column("user_embedding").combine_chunks().flatten().to_numpy().reshape(-1, 128)
        rows.append(pd.DataFrame({"feed_id": t.column("feed_id").to_numpy(), "ts": t.column("timestamp").to_numpy(),
                                  "user_id": t.column("user_id").to_numpy()}))
        embs.append(e)
    d = pd.concat(rows, ignore_index=True)
    d["day"] = (d.ts + 3 * 3600) // 86400 - 20702
    d["split"] = split
    return d, np.concatenate(embs)


tr, etr = load("train", sorted(glob.glob(D + r"\train\impressions\*.parquet"))[:64])
va, eva = load("val", sorted(glob.glob(D + r"\val\impressions\*.parquet")))
te, ete = load("test", sorted(glob.glob(D + r"\test\impressions\*.parquet")))
d = pd.concat([tr, va, te], ignore_index=True)
E = np.concatenate([etr, eva, ete])
d["h"] = [hash(E[i].tobytes()) for i in range(len(E))]
d = d[d.user_id != 0]
print(f"лент (не аноним): train {int((d.split == 'train').sum())} (64 файла из 512), val {int((d.split == 'val').sum())}, test {int((d.split == 'test').sum())}", flush=True)
# (1) пары лент одного пользователя внутри train
g = d[d.split == "train"].sort_values(["user_id", "ts"])
g = g[g.groupby("user_id").feed_id.transform("size") >= 2]
a = g.groupby("user_id").head(1).set_index("user_id")
b = g.groupby("user_id").tail(1).set_index("user_id")
same = a.h == b.h
dd = b.day - a.day
dt = (b.ts - a.ts) / 60
print(f"(1) train, первая и последняя лента пользователя ({len(a)} пользователей): эмбеддинг одинаков у {same.mean():.3f}", flush=True)
for lo, hi in ((0, 0), (1, 2), (3, 6), (7, 20)):
    m = (dd >= lo) & (dd <= hi)
    print(f"    разница дней {lo}–{hi}: одинаков {same[m].mean():.3f} (n {int(m.sum())})", flush=True)
m0 = dd == 0
for lo, hi in ((0, 10), (10, 60), (60, 240), (240, 1440)):
    m = m0 & (dt >= lo) & (dt < hi)
    print(f"    тот же день, разница {lo}–{hi} мин: одинаков {same[m].mean():.3f} (n {int(m.sum())})", flush=True)
# (2) между частями
for s2 in ("val", "test"):
    x = d[d.split == "train"].groupby("user_id").tail(1).set_index("user_id")
    y = d[d.split == s2].groupby("user_id").head(1).set_index("user_id")
    j = x.join(y, lsuffix="_tr", rsuffix="_v", how="inner")
    print(f"(2) train → {s2}: общих пользователей {len(j)}, эмбеддинг одинаков {np.mean(j.h_tr == j.h_v):.3f}", flush=True)
# (3) внутри test у пользователей с 2+ лентами
g = d[d.split == "test"].sort_values(["user_id", "ts"])
g = g[g.groupby("user_id").feed_id.transform("size") >= 2]
a = g.groupby("user_id").head(1).set_index("user_id")
b = g.groupby("user_id").tail(1).set_index("user_id")
print(f"(3) test, 2+ ленты: пользователей {len(a)}, эмбеддинг одинаков {np.mean(a.h == b.h):.3f}", flush=True)
