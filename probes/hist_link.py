"""05.12: связь лент через историю. Лента F и более поздняя лента G того же устройства/человека: история G (новые события первыми)
содержит историю F со сдвигом j >= 1 — значит, первые j событий G случились после F, среди них может быть клик из F.
Ищем по всем лентам val ∪ test: окно из K самых новых событий F встречается в истории G на сдвиге j >= 1, G позже F.
Для лент val (есть метки) — сколько связей, сколько кликов F находится среди новых событий G, и прирост NDCG, если поднять такие товары наверх
поверх eq_kd7 (окно «до конца дня»). Для test — сколько оцениваемых лент связано (без меток)."""
import glob
import sys
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

K = 6
COLS = ["feed_id", "user_id", "timestamp", "item_id", "history__item_id", "history__event_type", "history__event_source"]
parts = []
for split in ("val", "test"):
    t = pq.read_table(sorted(glob.glob(rf"D:\avitoTech\competition\competition\{split}\impressions\*.parquet")),
                      columns=COLS + (["target"] if split == "val" else []))
    parts.append((split, t))

feeds = []   # (split, feed_id, user_id, ts, cand list, target list|None, hist items, hist et, hist es)
for split, t in parts:
    d = t.to_pydict()
    for i in range(t.num_rows):
        feeds.append((split, d["feed_id"][i], d["user_id"][i], d["timestamp"][i], d["item_id"][i],
                      d["target"][i] if split == "val" else None,
                      np.asarray(d["history__item_id"][i], np.int64), d["history__event_type"][i], d["history__event_source"][i]))
print("лент", len(feeds), flush=True)
P = np.uint64(1000003)
pw = np.array([P ** np.uint64(i) for i in range(K)], np.uint64)


def win_hashes(h):
    if len(h) < K:
        return np.empty(0, np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(h.astype(np.uint64), K)
    return (w * pw).sum(1, dtype=np.uint64)


hs, fi, off = [], [], []
for n, f in enumerate(feeds):
    x = win_hashes(f[6])
    hs.append(x); fi.append(np.full(len(x), n, np.int64)); off.append(np.arange(len(x)))
hs = np.concatenate(hs); fi = np.concatenate(fi); off = np.concatenate(off)
o = np.argsort(hs); hs, fi, off = hs[o], fi[o], off[o]
print("окон", len(hs), flush=True)

links = {}   # F -> (G, j)
for n, f in enumerate(feeds):
    h = f[6]
    if len(h) < K:
        continue
    q = (h[:K].astype(np.uint64) * pw).sum(dtype=np.uint64)
    a, b = np.searchsorted(hs, q), np.searchsorted(hs, q, side="right")
    best = None
    for g, j in zip(fi[a:b], off[a:b]):
        G = feeds[g]
        if g == n or j < 1 or G[3] <= f[3]:
            continue
        if not np.array_equal(G[6][j:j + K], h[:K]):
            continue
        if best is None or G[3] < feeds[best[0]][3]:
            best = (g, j)
    if best is not None:
        links[n] = best

for split in ("val", "test"):
    idx = [n for n, f in enumerate(feeds) if f[0] == split]
    anon = [n for n in idx if feeds[n][2] == 0]
    lk = [n for n in idx if n in links]
    lka = [n for n in anon if n in links]
    same_u = sum(1 for n in lk if feeds[links[n][0]][2] == feeds[n][2] and feeds[n][2] != 0)
    print(f"{split}: лент {len(idx)}, связано с более поздней лентой {len(lk)} (у анонимов {len(lka)} из {len(anon)}; тот же user_id у {same_u})", flush=True)

# val: сколько кликов F среди новых событий G и прирост NDCG поверх eq_kd7
t = pq.read_table(r"D:\avitoTech\competition\runs\eq_kd7_day\val_pred.parquet")
vf = t.column("feed_id").to_numpy().astype(np.int64); vi = t.column("item_id").to_numpy().astype(np.int64)
vy = t.column("target").to_numpy().astype(np.float64); vs = t.column("score").to_numpy().astype(np.float64)
pos = {(int(a), int(b)): n for n, (a, b) in enumerate(zip(vf, vi))}
boost = np.zeros(len(vf))
hit = tot = nlink = 0
for n, f in enumerate(feeds):
    if f[0] != "val" or n not in links:
        continue
    G, j = feeds[links[n][0]], links[n][1]
    new = set(int(x) for x in G[6][:j])
    nlink += 1
    for it, y in zip(f[4], f[5]):
        if y:
            tot += 1; hit += int(it in new)
        if it in new:
            boost[pos[(int(f[1]), int(it))]] = 1.0
print(f"val: связанных лент {nlink}; кликов в них {tot}, из них найдено среди новых событий G {hit}", flush=True)
s2 = vs + 100.0 * boost
f1, n1 = ndcg_per_feed(vf, vs, vy); f2, n2 = ndcg_per_feed(vf, s2, vy)
d = np.asarray(n2) - np.asarray(n1)
print(f"val NDCG eq_kd7 {np.mean(n1):.5f} -> с подъёмом найденных {np.mean(n2):.5f} (Δ {d.mean():+.5f}; лент с изменением {(d != 0).sum()})")
