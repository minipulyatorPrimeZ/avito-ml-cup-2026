#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 24: статистики товара и пользователя «из прошлого» для бустинга (как --istat в сетях).

Зачем: в признаках бустинга extra1 статистики (item_n, item_y, item_dctr, user_*, ucat_*) для строки train считаются по остальным
15/16 файлов train, включая дни ПОСЛЕ строки: у 93% кандидатов строк train товар «известен» против 65% на val, «кликали» 40% против 19%.
Бустинг учится в мире, где почти все товары знакомы, и проигрывает сети на незнакомых (30% позитивов val: −0.0445).
Здесь строка train видит только прошлое с отставанием (корзины istats.npz: дни 0–4 — нет статистики, 5–8 — дни 0–4, 11–13 — дни 0–8),
val/test — весь train (окно 3), как у сетей.

Выход: D:\\avitoTech\\feats\\istlag\\{train,val,test}\\<имена файлов feats>.parquet (порядок строк как в feats):
  il_n, il_y, il_ctr, il_seen (товар), il_un, il_uctr (пользователь), il_win (номер окна), il_ctr_z, il_ctr_rk (в ленте)
  python 24_istlag_feats.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

T0 = time.time()
DATA = Path(r"D:\avitoTech\competition\competition")
FEATS = Path(r"D:\avitoTech\feats")
OUT = FEATS / "istlag"


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def in_feed(feed, s):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    lens = np.diff(np.r_[start, len(feed)])
    gid = np.repeat(np.arange(len(start)), lens)
    nn_ = np.bincount(gid)
    m = np.bincount(gid, s) / nn_
    v = np.bincount(gid, (s - m[gid]) ** 2) / nn_
    z = (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)
    o = np.lexsort((s, gid))
    rk = np.empty(len(s))
    rk[o] = np.arange(len(s)) - np.repeat(start, lens)
    return (rk / np.maximum(lens[gid] - 1, 1)).astype(np.float32), z.astype(np.float32)


def raw_feats(f, split):
    t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "item_id"])
    ic = t.column("item_id").combine_chunks()
    ln = ic.value_lengths().to_numpy()
    items = ic.values.to_numpy().astype(np.int64)
    fe = np.repeat(t.column("feed_id").to_numpy(), ln)
    users = np.repeat(t.column("user_id").to_numpy(), ln)
    if split == "train":
        win = np.repeat(n.day_bucket(t.column("timestamp").to_numpy()), ln)      # 0 (A: нет), 1 (B: A), 2 (C: A+B)
    else:
        win = np.full(len(items), 3)
    X = np.zeros((len(items), 7), np.float32)
    for v in (1, 2, 3):
        mk = win == v
        if mk.any():
            n_, y_, l_ = n.istat_lookup(n.ISTAT["item"][v], items[mk])
            X[mk, 0], X[mk, 1], X[mk, 2], X[mk, 3] = np.log1p(n_), np.log1p(y_), l_, n_ > 0
            un, _, ul = n.istat_lookup(n.ISTAT["user"][v], users[mk])
            X[mk, 4], X[mk, 5] = np.log1p(un), ul
    X[:, 6] = win
    return fe.astype(np.int64), items, X


def main():
    n.load_istat()
    for split in ("train", "val", "test"):
        names = sorted(p.name for p in (FEATS / split).glob("*.parquet"))
        (OUT / split).mkdir(parents=True, exist_ok=True)
        raw = [p for p in parts(str(DATA), split) if p.name in set(names)]
        assert len(raw) == len(names), (split, len(raw), len(names))
        for f in raw:
            dst = OUT / split / f.name
            if dst.exists():
                continue
            fe, it, X = raw_feats(f, split)
            key = fe * (1 << 31) + it
            o = np.argsort(key)
            t = pq.read_table(FEATS / split / f.name, columns=["feed_id", "item_id"])
            ff, ii = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()
            kk = ff.astype(np.int64) * (1 << 31) + ii.astype(np.int64)
            j = o[np.searchsorted(key[o], kk)]
            assert (key[j] == kk).all(), f.name
            Y = X[j]
            rk, z = in_feed(ff, Y[:, 2] * Y[:, 3] - 3 * (1 - Y[:, 3]))     # CTR известных, неизвестные — внизу
            cols = {"feed_id": t.column("feed_id"), "item_id": t.column("item_id")}
            for c, name in enumerate(["il_n", "il_y", "il_ctr", "il_seen", "il_un", "il_uctr", "il_win"]):
                cols[name] = pa.array(Y[:, c])
            cols["il_ctr_z"], cols["il_ctr_rk"] = pa.array(z), pa.array(rk)
            tmp = OUT / split / (f.stem + ".tmp")
            pq.write_table(pa.table(cols), tmp, compression="zstd")
            os.replace(tmp, dst)
        cov = []
        for nm in names[:8]:
            tt = pq.read_table(OUT / split / nm, columns=["il_seen"]).column(0).to_numpy()
            cov.append(tt.mean())
        log(f"{split}: {len(names)} файлов; доля кандидатов с известным товаром (8 файлов) {np.mean(cov):.3f}")
    log("готово")


if __name__ == "__main__":
    main()
