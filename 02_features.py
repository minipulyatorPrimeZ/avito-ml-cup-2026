#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 2: признаки для каждого кандидата.

Результат: <out>/<split>/part-XXXXX.parquet — одна строка на кандидата:
  feed_id, item_id, user_id, target (train/val), pos (train), + ~90 признаков.

Train огромный (3.15 млн лент), поэтому берём каждый N-й parquet-файл (--train-every,
по умолчанию 16 → ~200 тыс. лент, ~15 млн строк). Файлы обрабатываются параллельно.

Запуск (Windows, из папки со скриптами):
  python 02_features.py --data "D:\\avitoTech\\competition" --out feats
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import L, col, find_root, load_emb, parts

FEATS = ["f1", "f2", "f3", "f4", "f5"]
ETYPES = list(range(1, 11))
DECAY = 0.95 ** np.arange(256)


# ------------------------------------------------------------------ popularity
def _count_file(args):
    f, = args
    pf = pq.ParquetFile(f)
    t = pf.read(columns=["item_id", "history__item_id"])
    a = L(t.column("item_id")).flat().astype(np.int64)
    h = L(t.column("history__item_id")).flat().astype(np.int64)
    ua, ca = np.unique(a, return_counts=True)
    uh, ch = np.unique(h, return_counts=True)
    return t.num_rows, ua, ca, uh, ch


def popularity(data, split, out, workers):
    """Частоты item в кандидатах и в истории по ВСЕЙ части датасета (на одну ленту)."""
    path = out / f"popularity_{split}.npz"
    if path.exists():
        return path
    t0 = time.time()
    cand, hist, nfeeds = np.zeros(1, np.float64), np.zeros(1, np.float64), 0

    def add(acc, u, c):
        if len(u) == 0:
            return acc
        if u.max() >= len(acc):
            acc = np.pad(acc, (0, int(u.max()) + 1 - len(acc)))
        acc[u] += c
        return acc

    with Pool(workers) as pool:
        for n, ua, ca, uh, ch in pool.imap_unordered(_count_file, [(f,) for f in parts(data, split)]):
            nfeeds += n
            cand = add(cand, ua, ca)
            hist = add(hist, uh, ch)
    np.savez(path, cand=(cand / nfeeds).astype(np.float32), hist=(hist / nfeeds).astype(np.float32))
    print(f"  popularity[{split}]: {nfeeds:,} лент, {time.time() - t0:.0f}s", flush=True)
    return path


def warm_cache(data, split):
    """Один последовательный проход по файлу эмбеддингов, чтобы Windows закэшировала его в RAM.
    Без этого случайные чтения с HDD идут часами."""
    path = Path(data) / split / "item_embeddings" / "data.memmap"
    size, done, t0 = path.stat().st_size, 0, time.time()
    with open(path, "rb", buffering=0) as fh:
        while True:
            chunk = fh.read(64 * 2 ** 20)
            if not chunk:
                break
            done += len(chunk)
    dt = time.time() - t0
    print(f"  кэш эмбеддингов {split}: {size / 1e9:.1f} GB за {dt:.0f}s ({size / 1e6 / max(dt, 1e-3):.0f} MB/s)", flush=True)


# ------------------------------------------------------------------ features
def rank_pct(x):
    """Процентильный ранг внутри ленты (0..1)."""
    n = len(x)
    if n <= 1:
        return np.zeros(n, np.float32)
    r = np.empty(n)
    r[np.argsort(x, kind="stable")] = np.arange(n)
    return (r / (n - 1)).astype(np.float32)


def normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-6)


def lookup(arr, ids):
    out = np.zeros(len(ids), np.float32)
    m = (ids >= 0) & (ids < len(arr))
    out[m] = arr[ids[m]]
    return out


def feed_features(E, c, cat, F, ei, u, h, hc, he, hidx, pop):
    M = len(c)
    out = {}
    for k in FEATS:
        x = F[k]
        out[k] = x
        out[k + "_rk"] = rank_pct(x)
        out[k + "_z"] = ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)
    out["category_id"] = cat.astype(np.float32)
    out["n_cand"] = np.full(M, M, np.float32)
    H = len(h)
    out["hist_len"] = np.full(M, H, np.float32)

    # эмбеддинги кандидатов и пользователя
    X = np.zeros((M, 128), np.float32)
    ok = ei >= 0
    if ok.any():
        X[ok] = E[ei[ok]]
    Xn = normalize(X)
    un = normalize(u)
    out["emb_missing"] = (~ok).astype(np.float32)
    out["item_norm"] = np.linalg.norm(X, axis=1)
    out["user_norm"] = np.full(M, np.linalg.norm(u), np.float32)
    out["user_dot"] = X @ u
    out["user_cos"] = Xn @ un
    out["user_cos_rk"] = rank_pct(out["user_cos"])
    cen = normalize(Xn.mean(0))
    out["feed_centroid_cos"] = Xn @ cen
    out["feed_centroid_user_cos"] = np.full(M, float(cen @ un), np.float32)

    # история: сходство кандидата с событиями пользователя
    hv = hidx >= 0
    if hv.any():
        Hn = normalize(E[hidx[hv]].astype(np.float32))
        het = he[hv]
        rec = np.nonzero(hv)[0]                      # индекс давности (0 = самое свежее)
        S = Xn @ Hn.T                                # M x Hv
        out["h_max"] = S.max(1)
        for k in (1, 5, 20, 50):
            out[f"h_max{k}"] = S[:, :k].max(1)
        out["h_mean"] = Xn @ normalize(Hn.mean(0))
        out["h_mean20"] = Xn @ normalize(Hn[:20].mean(0))
        kk = min(5, S.shape[1])
        out["h_top5"] = np.sort(S, axis=1)[:, -kk:].mean(1)
        w = DECAY[rec]
        out["h_decay"] = (S * w).sum(1) / w.sum()
        out["h_argmax_rec"] = rec[S.argmax(1)].astype(np.float32)
        out["h_cnt_sim08"] = (S > 0.8).sum(1).astype(np.float32)
        for e in ETYPES:
            m = het == e
            out[f"h_max_et{e}"] = S[:, m].max(1) if m.any() else np.full(M, -1, np.float32)
        out["user_hist_cos"] = np.full(M, float(normalize(Hn.mean(0)) @ un), np.float32)
    else:
        for k in ["h_max", "h_max1", "h_max5", "h_max20", "h_max50", "h_mean", "h_mean20", "h_top5",
                  "h_decay", "user_hist_cos"] + [f"h_max_et{e}" for e in ETYPES]:
            out[k] = np.full(M, -1, np.float32)
        out["h_argmax_rec"] = np.full(M, 300, np.float32)
        out["h_cnt_sim08"] = np.zeros(M, np.float32)
    for k in ("h_max", "h_max20", "h_top5"):
        out[k + "_rk"] = rank_pct(out[k])
    out["h_max20_minus_feed"] = out["h_max20"] - out["h_max20"].mean()

    # история: категории
    if H:
        same = cat[:, None] == hc[None, :]            # M x H
        out["cat_cnt"] = same.sum(1).astype(np.float32)
        out["cat_share"] = out["cat_cnt"] / H
        out["cat_cnt20"] = same[:, :20].sum(1).astype(np.float32)
        anyc = same.any(1)
        out["cat_first"] = np.where(anyc, same.argmax(1), 300).astype(np.float32)
        for e in ETYPES:
            m = he == e
            out[f"cat_et{e}"] = same[:, m].sum(1).astype(np.float32) if m.any() else np.zeros(M, np.float32)
    else:
        for k in ["cat_cnt", "cat_share", "cat_cnt20"] + [f"cat_et{e}" for e in ETYPES]:
            out[k] = np.zeros(M, np.float32)
        out["cat_first"] = np.full(M, 300, np.float32)
    for e in ETYPES:
        out[f"u_et{e}"] = np.full(M, float((he == e).mean()) if H else 0.0, np.float32)
    # контекст ленты: сколько кандидатов той же категории
    uc, inv, cnt = np.unique(cat, return_inverse=True, return_counts=True)
    out["cat_feed_share"] = (cnt[inv] / M).astype(np.float32)

    # популярность внутри своей части датасета (доступно и на test)
    out["pop_cand"] = lookup(pop["cand"], c)
    out["pop_hist"] = lookup(pop["hist"], c)
    out["pop_cand_rk"] = rank_pct(out["pop_cand"])
    return out


def _features_file(args):
    f, split, data, out_dir, pop_path = args
    dst = Path(out_dir) / split / (Path(f).stem + ".parquet")
    if dst.exists():
        return str(dst), 0
    E = load_emb(data, split)
    z = np.load(pop_path)
    pop = {"cand": z["cand"], "hist": z["hist"]}
    t = pq.read_table(f)
    n = t.num_rows
    C = {name: L(t.column(name)) for name in t.column_names if pa.types.is_list(t.schema.field(name).type)}
    fid = t.column("feed_id").to_numpy()
    uid = t.column("user_id").to_numpy()
    ts = t.column("timestamp").to_numpy().astype(np.int64)
    cols = {}
    for i in range(n):
        c = C["item_id"][i].astype(np.int64)
        M = len(c)
        F = {k: C[k][i].astype(np.float32) for k in FEATS}
        o = feed_features(E, c, C["category_id"][i].astype(np.int16), F, C["item_id__embedding_idx"][i],
                          C["user_embedding"][i].astype(np.float32), C["history__item_id"][i],
                          C["history__category_id"][i].astype(np.int16), C["history__event_type"][i],
                          C["history__item_id__embedding_idx"][i], pop)
        o["feed_id"] = np.full(M, fid[i], np.int32)
        o["item_id"] = c.astype(np.int32)
        o["user_id"] = np.full(M, uid[i], np.int32)
        o["hour"] = np.full(M, ((ts[i] + 3 * 3600) // 3600) % 24, np.float32)
        o["target"] = C["target"][i].astype(np.int8) if "target" in C else np.full(M, -1, np.int8)
        o["pos"] = C["pos"][i].astype(np.float32) if "pos" in C else np.full(M, np.nan, np.float32)
        for k, v in o.items():
            cols.setdefault(k, []).append(v)
    tbl = pa.table({k: (lambda x: x.astype(np.float32) if x.dtype.kind == "f" else x)(np.concatenate(cols[k]))
                    for k in sorted(cols)})
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, dst)
    return str(dst), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--out", default="feats", type=Path)
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--train-every", type=int, default=16, help="брать каждый N-й файл train")
    ap.add_argument("--train-offset", type=int, default=0, help="с какого файла начинать (для другой выборки)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    data = find_root(args.data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"Данные: {data}\nПризнаки: {out.resolve()}\nПроцессов: {args.workers}", flush=True)
    t0 = time.time()
    for split in args.splits.split(","):
        print(f"\n== {split}", flush=True)
        pop_path = popularity(data, split, out, args.workers)
        fs = parts(data, split)
        if split == "train":
            fs = fs[args.train_offset::args.train_every]
        jobs = [(str(f), split, str(data), str(out), str(pop_path)) for f in fs]
        jobs = [j for j in jobs if not (out / split / (Path(j[0]).stem + ".parquet")).exists()]
        if not jobs:
            print("  всё уже посчитано", flush=True)
            continue
        warm_cache(data, split)
        done = 0
        with Pool(args.workers) as pool:
            for path, n in pool.imap_unordered(_features_file, jobs):
                done += 1
                print(f"  {split}: файлов {done}/{len(jobs)}  (+{n} лент)  t={time.time() - t0:.0f}s", flush=True)
    print(f"\nГотово за {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
