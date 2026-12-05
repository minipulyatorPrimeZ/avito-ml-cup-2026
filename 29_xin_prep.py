#!/usr/bin/env python3
"""05.12 (J7): доп. входы кандидата для nn_rank.py --xin из чужой выгрузки в ключах (feed_id, item_id).
Источник: SRC/<split>/*.parquet со столбцами feed_id, item_id и числовыми признаками (любая разбивка на файлы).
Выход: OUT/<split>/<часть>.npy — float16 [строки части в её порядке, K], уже преобразованные и нормированные, + OUT/meta.json.
Преобразование столбца: log1p, если min >= 0 и p99 > 10 (счётчики), иначе как есть; затем (x − среднее) / std по train, обрезка ±5.
Повтор ключа (лента 1233995 в train): одинаковые значения — берём первую копию; разные — первую, число расхождений в meta.
Строка без значения — 0 (среднее по train) и счёт в meta («coverage»).
  python 29_xin_prep.py --src <выгрузка> --out <папка> [--cols a,b] [--splits train val test] [--stats-split train] [--train-every 1]"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def keys(f, i):
    return (np.asarray(f).astype(np.int64) << 32) | (np.asarray(i).astype(np.int64) & 0xFFFFFFFF)


def load_src(src, split, cols, feeds=None):
    files = sorted(glob.glob(os.path.join(src, split, "*.parquet")))
    assert files, f"нет {src}/{split}/*.parquet"
    sch = pq.read_schema(files[0])
    if cols is None:
        cols = [n for n in sch.names if n not in ("feed_id", "item_id")]
    if feeds is None:
        t = pq.read_table(files, columns=["feed_id", "item_id"] + cols)
    else:   # только строки нужных лент (обработка train группами частей — память / число групп)
        import pyarrow as pa
        import pyarrow.dataset as ds
        flt = ds.field("feed_id").isin(pa.array(np.asarray(feeds), type=sch.field("feed_id").type))
        t = ds.dataset(files, format="parquet").to_table(columns=["feed_id", "item_id"] + cols, filter=flt)
    k = keys(t.column("feed_id").to_numpy(), t.column("item_id").to_numpy())
    X = np.stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in cols], 1)
    del t
    if len(k) == 0:
        return k, X.reshape(0, len(cols)), cols, 0, 0
    o = np.argsort(k, kind="stable")
    k, X = k[o], X[o]
    dup = np.flatnonzero(k[1:] == k[:-1])
    conflicts = int(np.sum(np.any(X[dup] != X[dup + 1], axis=1))) if len(dup) else 0
    keep = np.r_[True, k[1:] != k[:-1]]
    log(f"{split}: {len(k)} строк источника, {len(cols)} столбцов, повторов ключа {len(dup)} (с разными значениями {conflicts})")
    return k[keep], X[keep], cols, int(len(dup)), conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", default=r"D:\avitoTech\competition\competition")
    ap.add_argument("--cols", default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--stats-split", default="train", help="по какому сплиту считать преобразование и нормировку (train; val — только для проверки формата)")
    ap.add_argument("--train-every", type=int, default=1, help="брать каждую N-ю часть train (для теста формата; 1 — все)")
    ap.add_argument("--chunks", type=int, default=1, help="train группами частей: память ~ / chunks (при RAM < 32 ГБ — 8)")
    a = ap.parse_args()
    cols = a.cols.split(",") if a.cols else None
    a.out.mkdir(parents=True, exist_ok=True)
    meta_p = a.out / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    order = [a.stats_split] + [s for s in a.splits if s != a.stats_split] if a.stats_split in a.splits else a.splits
    if a.stats_split not in a.splits:
        assert meta.get("mean") is not None, "нормировки нет: добавьте --stats-split в --splits"
    for split in order:
        files = sorted(glob.glob(os.path.join(a.data, split, "impressions", "*.parquet")))
        if split == "train":
            files = files[::a.train_every]
        groups = [list(g) for g in np.array_split(np.array(files, dtype=object), a.chunks if split == "train" else 1) if len(g)]
        od = a.out / split
        od.mkdir(exist_ok=True)
        miss = tot = ndup = ncf = 0
        t0 = time.time()
        n = 0
        for gi, grp in enumerate(groups):
            feeds = None
            if len(groups) > 1:
                feeds = np.unique(np.concatenate([pq.read_table(f, columns=["feed_id"]).column("feed_id").to_numpy() for f in grp]))
            k, X, cols_, d1, d2 = load_src(a.src, split, cols, feeds)
            cols = cols_; ndup += d1; ncf += d2
            if split == a.stats_split and gi == 0:
                sub = X[np.random.default_rng(0).choice(len(X), min(len(X), 20_000_000), replace=False)]
                uselog = [bool(np.nanmin(sub[:, j]) >= 0 and np.nanpercentile(sub[:, j], 99) > 10) for j in range(len(cols))]
                T = np.where(np.array(uselog)[None, :], np.log1p(np.maximum(sub, 0)), sub)
                mean = np.nanmean(T, 0).astype(np.float64); std = np.nanstd(T, 0).astype(np.float64) + 1e-6
                meta.update({"cols": cols, "log1p": uselog, "mean": mean.tolist(), "std": std.tolist(), "src": str(a.src),
                             "stats_split": a.stats_split, "made": time.strftime("%d.%m %H:%M")})
                log("преобразование: " + ", ".join(f"{c}{' (log1p)' if u else ''}" for c, u in zip(cols, uselog)))
                del sub, T
            assert meta.get("cols") == cols, "состав столбцов отличается от нормировки"
            uselog = np.array(meta["log1p"]); mean = np.array(meta["mean"]); std = np.array(meta["std"])
            for f in grp:
                p_out = od / (Path(f).name + ".npy")
                t = pq.read_table(f, columns=["feed_id", "item_id"])
                lens = pc.list_value_length(t.column("item_id")).to_numpy().astype(np.int64)
                rk = keys(np.repeat(t.column("feed_id").to_numpy(), lens), pc.list_flatten(t.column("item_id")).to_numpy())
                if len(k):
                    pos = np.minimum(np.searchsorted(k, rk), len(k) - 1)
                    ok = k[pos] == rk
                    v = X[pos].astype(np.float64)
                else:
                    ok = np.zeros(len(rk), bool)
                    v = np.zeros((len(rk), len(cols)))
                v = np.where(uselog[None, :], np.log1p(np.maximum(v, 0)), v)
                v = np.clip((v - mean) / std, -5, 5)
                v[~ok] = 0.0
                v = np.nan_to_num(v, nan=0.0)
                miss += int((~ok).sum()); tot += len(rk)
                with open(str(p_out) + ".tmp", "wb") as fh:
                    np.save(fh, v.astype(np.float16))
                os.replace(str(p_out) + ".tmp", p_out)
                if n % 64 == 0:
                    log(f"{split}: {n + 1}/{len(files)} частей, без значения {miss / max(tot, 1):.5f}")
                n += 1
            del k, X
        meta.setdefault("coverage", {})[split] = {"rows": tot, "missing": miss, "dup_keys": ndup, "dup_conflicts": ncf, "parts": len(files)}
        log(f"{split}: готово за {time.time() - t0:.0f} с, строк {tot}, без значения {miss} ({miss / max(tot, 1):.5f})")
        tmp = str(meta_p) + ".tmp"
        Path(tmp).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, meta_p)


if __name__ == "__main__":
    main()
