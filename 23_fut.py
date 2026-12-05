#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 23: цель «будущего намерения» для вспомогательной головы (nn_rank.py --aux-fut).

Для ленты train пользователя u берём его СЛЕДУЮЩУЮ ленту в train; её история новее нашей — события между лентами
(новые события = до первого совпадения с самым свежим событием нашей истории). Кандидаты нашей ленты из них исключаются
(иначе это просто её клики). Для каждого кандидата: max cos(кандидат, новые события) — по всем (fut_all) и без 5 самых ранних,
сразу после ленты (fut_late: меньше следов «листал похожие после клика»).
Только цель обучения (в val/test будущего нет и не нужно). Оракул на не виденных сетью лентах: +0.014 NDCG сверх сети
(сразу после ленты +0.020, позже +0.007, не из ленты +0.005) — D:\\avitoTech\\tmp\\future_intent.py.

Выход: D:\\avitoTech\\feats\\fut\\train\\<файл>.npz: x float16 [строк, 2] (fut_all, fut_late; NaN — нет цели),
sday int8 [строк] (день следующей ленты; для дальнего режима цель берётся, только если sday <= day_max), DONE.
  python 23_fut.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parts  # noqa: E402

T0 = time.time()
DATA = Path(r"D:\avitoTech\competition\competition")
OUT = Path(r"D:\avitoTech\feats\fut")
MAXNEW = 48


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def first_item(col):
    """первый элемент каждого списка (самое свежее событие) или -1"""
    a = col.combine_chunks()
    ln = a.value_lengths().to_numpy(zero_copy_only=False)
    off = a.offsets.to_numpy()[:-1]
    v = a.values.to_numpy()
    return np.where(ln > 0, v[np.minimum(off, len(v) - 1)], -1).astype(np.int64)


def main():
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
    if (OUT / "DONE").exists():
        log("уже готово")
        return
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    files = parts(DATA, "train")
    # ---- проход 1: индекс лент
    idx, newest = [], []
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "history__item_id"])
        n = t.num_rows
        idx.append(np.stack([t.column("user_id").to_numpy().astype(np.int64), t.column("timestamp").to_numpy().astype(np.int64),
                             np.full(n, fi), np.arange(n), t.column("feed_id").to_numpy().astype(np.int64)], 1))
        newest.append(first_item(t.column("history__item_id")))
        if fi % 128 == 0:
            log(f"индекс: файл {fi + 1}/{len(files)}")
    idx, newest = np.concatenate(idx), np.concatenate(newest)
    keep = idx[:, 0] != 0
    idx, newest = idx[keep], newest[keep]
    o = np.lexsort((idx[:, 1], idx[:, 0]))
    idx, newest = idx[o], newest[o]
    has_next = np.r_[idx[1:, 0] == idx[:-1, 0], False]
    pi = np.flatnonzero(has_next)            # предшественник
    si = pi + 1                              # следующая лента
    log(f"лент с пользователем {len(idx):,}; со следующей лентой {len(pi):,} ({len(pi) / len(idx):.3f})")
    # ---- проход 2: новые события из историй следующих лент
    by_file = {}
    for p, s in zip(pi.tolist(), si.tolist()):
        by_file.setdefault(int(idx[s, 2]), []).append((int(idx[s, 3]), p))
    new_ev = {}                               # feed_id предшественника -> (item_ids, emb_idx) новых событий (новые -> старые)
    sday = {}
    for k, (fi, lst) in enumerate(sorted(by_file.items())):
        t = pq.read_table(files[fi], columns=["history__item_id", "history__item_id__embedding_idx"])
        hi, he = t.column(0).combine_chunks(), t.column(1).combine_chunks()
        off = hi.offsets.to_numpy()
        hv, ev = hi.values.to_numpy(), he.values.to_numpy()
        for row, p in lst:
            h = hv[off[row]:off[row + 1]]
            if len(h) == 0 or newest[p] < 0:
                continue
            m = np.flatnonzero(h == newest[p])
            if len(m) == 0 or m[0] == 0:
                continue
            kk = int(m[0])
            fid = int(idx[p, 4])
            new_ev[fid] = (h[:kk][:MAXNEW].astype(np.int64), ev[off[row]:off[row] + kk][:MAXNEW].astype(np.int64))
            sday[fid] = int((idx[p + 1, 1] + 3 * 3600) // 86400 - 20702)
        if k % 128 == 0:
            log(f"новые события: файл {k + 1}/{len(by_file)}, лент с целью {len(new_ev):,}")
    log(f"лент с выровненными новыми событиями: {len(new_ev):,}")
    # ---- проход 3: цель по кандидатам
    meta = DATA / "train" / "item_embeddings" / "data.meta"
    import json
    shp = tuple(json.loads(meta.read_text())["shape"])
    t0 = time.time()
    E = np.fromfile(DATA / "train" / "item_embeddings" / "data.memmap", dtype=np.int8).reshape(shp)
    log(f"эмбеддинги train в RAM за {time.time() - t0:.0f}s")
    n_has = n_rows = 0
    for fi, f in enumerate(files):
        dst = OUT / "train" / (f.name + ".npz")
        if dst.exists():
            continue
        t = pq.read_table(f, columns=["feed_id", "item_id", "item_id__embedding_idx"])
        ic, ec = t.column("item_id").combine_chunks(), t.column("item_id__embedding_idx").combine_chunks()
        coff = ic.offsets.to_numpy()
        iv, cv = ic.values.to_numpy(), ec.values.to_numpy()
        n = len(iv)
        x = np.full((n, 2), np.nan, np.float16)
        sd = np.full(n, -1, np.int8)
        for r, fid in enumerate(t.column("feed_id").to_numpy().tolist()):
            ne = new_ev.get(int(fid))
            if ne is None:
                continue
            a, b = coff[r], coff[r + 1]
            items, cemb = iv[a:b], cv[a:b]
            nitem, nemb = ne
            nc = ~np.isin(nitem, items) & (nemb >= 0)
            sel = np.flatnonzero(nc)
            if len(sel) == 0:
                continue
            V = E[nemb[sel]].astype(np.float32)
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-6
            okc = cemb >= 0
            C = np.zeros((len(items), 128), np.float32)
            C[okc] = E[cemb[okc]].astype(np.float32)
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-6
            S = C @ V.T                                   # [кандидаты, новые события]; столбцы: новые -> старые
            x[a:b, 0] = np.where(okc, S.max(1), np.nan)
            if len(sel) > 5:
                x[a:b, 1] = np.where(okc, S[:, :-5].max(1), np.nan)
            sd[a:b] = sday[int(fid)]
            n_has += b - a
        n_rows += n
        tmp = OUT / "train" / (f.name + ".tmp.npz")
        np.savez(tmp, x=x, sday=sd)
        os.replace(tmp, dst)
        if fi % 64 == 0:
            log(f"цель: файл {fi + 1}/{len(files)}; строк с целью {n_has / max(n_rows, 1):.3f}")
    (OUT / "DONE").write_text("ok")
    log(f"готово: строк с целью {n_has:,} из {n_rows:,}")


if __name__ == "__main__":
    main()
