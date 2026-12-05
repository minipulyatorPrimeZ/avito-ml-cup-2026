#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 21: «val2», большой отложенный набор для ДАЛЬНИХ сетей (обученных с --day-max 8).

В train около 12% лент показаны в случайном порядке (как val/test); их вероятность q — в feats\\rnd.npz (18_rand_weights.py).
Дальние сети учатся на днях 0–8 и лент дней 11–13 не видели. Случайные ленты этих дней (q >= --qmin) — отложенный набор
того же типа, что val/test, но в несколько раз больше val: ошибка парных сравнений примерно вдвое меньше.
Отставание статистик как у ближнего val: строки дней 11–13 видят istat A+B и covis P2 (дни 0–8), то есть 3–5 дней.

Пишет компактную копию в формате исходных данных (читается тем же nn_rank.Block, split = train):
  <out>\\train\\impressions\\part-v2-XXXXX.parquet     — отобранные ленты, все колонки (индексы эмбеддингов перенумерованы)
  <out>\\train\\item_embeddings\\data.memmap, data.meta — только нужные строки таблицы эмбеддингов train
  <out>\\covis_nn\\train\\<имя>.npz, <out>\\covis_pair\\train\\<имя>.npz — строки признаков covis для этих кандидатов
  <out>\\meta.npz (feed_id, q, day, ncand, user_id), <out>\\DONE
Оценка: eval_val2.py.   Запуск: python 21_val2.py   (~15 мин CPU, один поток)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parts  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def flat(col):
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    return a.value_lengths().to_numpy(zero_copy_only=False).astype(np.int64), a.flatten().to_numpy(zero_copy_only=False)


def save_npz(path, **kw):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **kw)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\avitoTech\competition\competition")
    ap.add_argument("--feats", default=r"D:\avitoTech\feats", type=Path)
    ap.add_argument("--out", default=r"D:\avitoTech\val2", type=Path)
    ap.add_argument("--qmin", type=float, default=0.5)
    ap.add_argument("--qmax", type=float, default=2.0, help="верхняя граница q (val3: ленты ранкера q < 0.5)")
    ap.add_argument("--file-mod", type=int, default=1, help="брать только файлы с i %% file_mod == file_rem (val3: каждый 4-й)")
    ap.add_argument("--file-rem", type=int, default=0)
    ap.add_argument("--day-min", type=int, default=11)
    ap.add_argument("--group", type=int, default=32, help="сколько исходных файлов в один выходной")
    ap.add_argument("--heartbeat", type=int, default=120)
    a = ap.parse_args()
    try:                                         # низкий приоритет: не мешать обучению на GPU
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
    out = a.out
    if (out / "DONE").exists():
        log(f"{out}\\DONE уже есть — пропуск")
        return
    imp = out / "train" / "impressions"
    for d in (imp, out / "train" / "item_embeddings", out / "covis_nn" / "train", out / "covis_pair" / "train"):
        d.mkdir(parents=True, exist_ok=True)
    for p in imp.glob("*"):                      # незавершённая прошлая попытка
        p.unlink()
    z = np.load(a.feats / "rnd.npz")
    rf, rq = z["feed_id"], z["q"]
    assert (np.diff(rf) > 0).all()
    emeta = json.loads((Path(a.data) / "train" / "item_embeddings" / "data.meta").read_text())
    nE = emeta["shape"][0]
    used = np.zeros(nE, bool)
    files = parts(a.data, "train")
    buf, names, meta = [], [], {k: [] for k in ("feed_id", "q", "day", "ncand", "user_id")}
    last = time.time()
    total = 0

    def flush(k):
        nonlocal buf
        if not buf:
            return
        name = f"part-v2-{k:05d}.parquet"
        t = pa.concat_tables([b[0] for b in buf])
        tmp = imp / (name + ".tmp")
        pq.write_table(t, tmp, compression="zstd")
        os.replace(tmp, imp / name)
        save_npz(out / "covis_nn" / "train" / (name + ".npz"), x=np.concatenate([b[1] for b in buf]))
        pl = np.concatenate([b[2] for b in buf])
        save_npz(out / "covis_pair" / "train" / (name + ".npz"), ptr=np.r_[0, np.cumsum(pl)].astype(np.int64),
                 ev=np.concatenate([b[3] for b in buf]), v=np.concatenate([b[4] for b in buf]))
        names.append(name)
        buf = []

    for i, f in enumerate(files):
        if i % a.file_mod != a.file_rem:
            if (i + 1) % a.group == 0 or i == len(files) - 1:
                flush(i // a.group)
            continue
        sc = pq.read_table(f, columns=["feed_id", "timestamp", "user_id"])
        fid = sc.column("feed_id").to_numpy()
        day = (sc.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
        j = np.searchsorted(rf, fid)
        assert (rf[j] == fid).all(), f
        q = rq[j]
        rows = np.flatnonzero((day >= a.day_min) & (q >= a.qmin) & (q < a.qmax))
        if len(rows):
            t = pq.read_table(f)
            ln, _ = flat(t.column("item_id"))
            coff = np.r_[0, np.cumsum(ln)]
            sub = t.take(pa.array(rows))
            cidx = np.concatenate([np.arange(coff[r], coff[r + 1]) for r in rows])
            zc = np.load(a.feats / "covis_nn" / "train" / (f.name + ".npz"))["x"]
            assert len(zc) == coff[-1], (f, len(zc), coff[-1])
            zp = np.load(a.feats / "covis_pair" / "train" / (f.name + ".npz"))
            ptr, ev, v = zp["ptr"], zp["ev"], zp["v"]
            assert len(ptr) == coff[-1] + 1
            pl = (ptr[1:] - ptr[:-1])[cidx]
            sl = [slice(ptr[coff[r]], ptr[coff[r + 1]]) for r in rows]
            buf.append((sub, zc[cidx], pl, np.concatenate([ev[s] for s in sl]), np.concatenate([v[s] for s in sl])))
            for col in ("item_id__embedding_idx", "history__item_id__embedding_idx"):
                x = flat(sub.column(col))[1]
                used[x[x >= 0]] = True
            meta["feed_id"].append(fid[rows])
            meta["q"].append(q[rows])
            meta["day"].append(day[rows].astype(np.int16))
            meta["ncand"].append(ln[rows].astype(np.int32))
            meta["user_id"].append(sc.column("user_id").to_numpy()[rows])
            total += len(rows)
        if (i + 1) % a.group == 0 or i == len(files) - 1:
            flush(i // a.group)
        if time.time() - last > a.heartbeat:
            last = time.time()
            log(f"отбор: файл {i + 1}/{len(files)}, лент {total:,}, осталось ~{(time.time() - T0) / (i + 1) * (len(files) - i - 1) / 60:.0f} мин")
    log(f"отобрано лент {total:,} в {len(names)} файлах; строк эмбеддингов нужно {int(used.sum()):,} из {nE:,}")

    # компактная таблица эмбеддингов и перенумерация индексов
    idx = np.flatnonzero(used)
    remap = np.full(nE, -1, np.int32)
    remap[idx] = np.arange(len(idx), dtype=np.int32)
    E = np.memmap(Path(a.data) / "train" / "item_embeddings" / "data.memmap", dtype=emeta["dtype"], mode="r", shape=tuple(emeta["shape"]))
    ed = out / "train" / "item_embeddings"
    with open(ed / "data.memmap.tmp", "wb") as fo:
        for s in range(0, len(idx), 500000):
            fo.write(np.ascontiguousarray(E[idx[s:s + 500000]]).tobytes())
            if time.time() - last > a.heartbeat:
                last = time.time()
                log(f"эмбеддинги: {s:,}/{len(idx):,}")
    os.replace(ed / "data.memmap.tmp", ed / "data.memmap")
    (ed / "data.meta").write_text(json.dumps({"dtype": emeta["dtype"], "shape": [int(len(idx)), 128], "order": emeta.get("order", "C")}))
    for name in names:
        t = pq.read_table(imp / name)
        for col in ("item_id__embedding_idx", "history__item_id__embedding_idx"):
            ln, x = flat(t.column(col))
            y = np.where(x >= 0, remap[np.maximum(x, 0)], -1).astype(np.int32)
            assert (y[x >= 0] >= 0).all()
            arr = pa.ListArray.from_arrays(pa.array(np.r_[0, np.cumsum(ln)].astype(np.int32)), pa.array(y, type=pa.int32()))
            t = t.set_column(t.column_names.index(col), col, arr)
        tmp = imp / (name + ".tmp")
        pq.write_table(t, tmp, compression="zstd")
        os.replace(tmp, imp / name)
    save_npz(out / "meta.npz", **{k: np.concatenate(v) for k, v in meta.items()})
    (out / "DONE").write_text("ok")
    m = {k: np.concatenate(v) for k, v in meta.items()}
    log(f"готово: {out}; лент {total:,}: q>0.9 {int((m['q'] > 0.9).sum()):,}; по дням " +
        ", ".join(f"{d}: {int((m['day'] == d).sum()):,}" for d in np.unique(m["day"])) +
        f"; средняя длина ленты {m['ncand'].mean():.0f}; таблица эмбеддингов {len(idx) * 128 / 1e9:.2f} ГБ")


if __name__ == "__main__":
    main()
