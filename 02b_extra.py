#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 2b: дополнительные признаки (дописываются к уже посчитанным).

1) Статистики из train БЕЗ утечки: считаются по тем файлам train, которые НЕ попали
   в обучающую подвыборку (по умолчанию 15/16 train). С поправкой на позицию:
   ожидаемое число позитивов E = Σ rate(pos), "debiased CTR" = (y + k) / (E + k).
   Уровни: item, категория, пользователь, пользователь×категория.
2) История по источнику события (event_source): max сходство и доля событий.
3) PCA-компоненты эмбеддингов кандидата и пользователя (16 + 8).

Результат: <feats>/<name>/<split>/<те же имена файлов>.parquet, строки в том же порядке,
что и в основных признаках. 03_train.py подключает их через --feats feats,feats\\extra1

Запуск:
  python 02b_extra.py --data "D:\\avitoTech\\competition\\competition" --feats D:\\avitoTech\\feats
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import L, find_root, load_emb, parts

SOURCES = list(range(0, 8))
K_SMOOTH = 3.0


def normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-6)


def rank_pct(x):
    n = len(x)
    if n <= 1:
        return np.zeros(n, np.float32)
    r = np.empty(n)
    r[np.argsort(x, kind="stable")] = np.arange(n)
    return (r / (n - 1)).astype(np.float32)


# ----------------------------------------------------------------- train stats
def position_curve(feats):
    """target rate по позиции, по уже посчитанной обучающей подвыборке."""
    cnt = np.zeros(2048)
    pos_ = np.zeros(2048)
    for f in sorted((Path(feats) / "train").glob("*.parquet")):
        t = pq.read_table(f, columns=["pos", "target"])
        p = np.clip(np.nan_to_num(t.column("pos").to_numpy(zero_copy_only=False), nan=0).astype(np.int64), 0, 2047)
        y = t.column("target").to_numpy().astype(np.float64)
        cnt += np.bincount(p, minlength=2048)
        pos_ += np.bincount(p, weights=y, minlength=2048)
    # сглаживание: окно растёт с позицией
    rate = np.zeros(2048)
    for i in range(2048):
        w = max(1, i // 10)
        lo, hi = max(0, i - w), min(2048, i + w + 1)
        rate[i] = (pos_[lo:hi].sum() + 1e-3) / (cnt[lo:hi].sum() + 1e-1)
    return rate


def _agg(keys, n, y, e):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, n), np.bincount(inv, y), np.bincount(inv, e)


def _stats_file(args):
    f, rate = args
    t = pq.read_table(f, columns=["feed_id", "user_id", "item_id", "category_id", "target", "pos"])
    it = L(t.column("item_id"))
    lens = it.lens()
    item = it.flat().astype(np.int64)
    cat = L(t.column("category_id")).flat().astype(np.int64) + 128
    y = L(t.column("target")).flat().astype(np.float64)
    p = np.clip(L(t.column("pos")).flat().astype(np.int64), 0, 2047)
    e = rate[p]
    user = np.repeat(t.column("user_id").to_numpy().astype(np.int64), lens)
    one = np.ones(len(item))
    res = {
        "item": _agg(item, one, y, e),
        "cat": _agg(cat, one, y, e),
        "user": _agg(user, one, y, e),
        "ucat": _agg(user * 256 + cat, one, y, e),
    }
    uu, uf = np.unique(t.column("user_id").to_numpy().astype(np.int64), return_counts=True)
    res["user_feeds"] = (uu, uf.astype(np.float64))
    return res


def train_stats(data, feats, out, every, offset, workers):
    """Статистики сохраняются папкой .npy, чтобы процессы читали их через mmap (общий кэш ОС)."""
    sdir = out / "train_stats"
    if (sdir / "item_keys.npy").exists():
        return sdir
    sdir.mkdir(parents=True, exist_ok=True)
    old = out / "train_stats.npz"
    if old.exists():                       # уже посчитано старой версией — просто конвертируем
        z = np.load(old)
        for k in z.files:
            np.save(sdir / f"{k}.npy", z[k])
        print("  train_stats: сконвертированы из npz", flush=True)
        return sdir
    t0 = time.time()
    rate = position_curve(feats)
    files = [f for i, f in enumerate(parts(data, "train")) if i % every != offset]
    if not files:
        raise SystemExit("Нет файлов train вне обучающей подвыборки")
    print(f"  статистики по {len(files)} файлам train (без обучающей подвыборки)...", flush=True)
    acc = {k: [] for k in ["item", "cat", "user", "ucat", "user_feeds"]}
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_stats_file, [(f, rate) for f in files])):
            for k in acc:
                acc[k].append(r[k])
            if (i + 1) % 50 == 0:
                print(f"    {i + 1}/{len(files)}  t={time.time() - t0:.0f}s", flush=True)
    save = {"rate": rate}
    for k in ["item", "cat", "user", "ucat"]:
        keys = np.concatenate([a[0] for a in acc[k]])
        u, inv = np.unique(keys, return_inverse=True)
        for j, name in enumerate(["n", "y", "e"], start=1):
            save[f"{k}_{name}"] = np.bincount(inv, np.concatenate([a[j] for a in acc[k]])).astype(np.float32)
        save[f"{k}_keys"] = u
    keys = np.concatenate([a[0] for a in acc["user_feeds"]])
    u, inv = np.unique(keys, return_inverse=True)
    save["user_feeds_keys"] = u
    save["user_feeds_n"] = np.bincount(inv, np.concatenate([a[1] for a in acc["user_feeds"]])).astype(np.float32)
    for k, v in save.items():
        np.save(sdir / f"{k}.npy", v)
    print(f"  train_stats готовы: {time.time() - t0:.0f}s, items={len(save['item_keys']):,} "
          f"users={len(save['user_keys']):,}", flush=True)
    return sdir


def lookup(keys, vals, q):
    idx = np.searchsorted(keys, q)
    idx = np.clip(idx, 0, len(keys) - 1)
    hit = keys[idx] == q
    return np.where(hit, vals[idx], 0).astype(np.float32)


# ----------------------------------------------------------------- PCA basis
def pca_basis(data, out):
    path = out / "pca.npz"
    if path.exists():
        return path
    rng = np.random.default_rng(0)
    E = load_emb(data, "val")
    idx = np.sort(rng.choice(E.shape[0], size=min(200000, E.shape[0]), replace=False))
    X = E[idx].astype(np.float32)
    X = normalize(X)
    mi = X.mean(0)
    _, _, Vi = np.linalg.svd(X - mi, full_matrices=False)
    U = []
    for f in parts(data, "val"):
        U.append(L(pq.read_table(f, columns=["user_embedding"]).column("user_embedding")).flat().reshape(-1, 128))
    U = normalize(np.concatenate(U).astype(np.float32))
    mu = U.mean(0)
    _, _, Vu = np.linalg.svd(U - mu, full_matrices=False)
    np.savez(path, mi=mi, Vi=Vi[:16], mu=mu, Vu=Vu[:8])
    return path


# ----------------------------------------------------------------- per file
_G = {}


def _init_worker(stats_dir, pca_path):
    """Один раз на процесс: статистики через mmap (без копирования в память процесса)."""
    _G["S"] = {p.stem: np.load(p, mmap_mode="r") for p in Path(stats_dir).glob("*.npy")}
    _G["P"] = {k: v for k, v in np.load(pca_path).items()}
    S = _G["S"]
    _G["gm"] = float(np.asarray(S["item_y"], np.float64).sum() / max(float(np.asarray(S["item_e"], np.float64).sum()), 1.0))


def _feed_rank(x, off):
    out = np.empty(len(x), np.float32)
    for a, b in zip(off[:-1], off[1:]):
        out[a:b] = rank_pct(x[a:b])
    return out


def _extra_file(args):
    f, split, data, base_file, dst = args
    if Path(dst).exists():
        return dst, 0
    E = load_emb(data, split)
    S, P, gm = _G["S"], _G["P"], _G["gm"]
    t = pq.read_table(f)
    C = {n: L(t.column(n)) for n in ["item_id", "category_id", "item_id__embedding_idx", "user_embedding",
                                     "history__event_source", "history__item_id__embedding_idx"]}
    fid = t.column("feed_id").to_numpy()
    uid = t.column("user_id").to_numpy().astype(np.int64)
    lens = C["item_id"].lens()
    off = np.r_[0, np.cumsum(lens)]
    N = int(off[-1])
    cols = {"feed_id": np.repeat(fid, lens).astype(np.int32),
            "item_id": C["item_id"].flat().astype(np.int32)}
    # --- статистики train: векторно для всего файла
    c = C["item_id"].flat().astype(np.int64)
    cat = C["category_id"].flat().astype(np.int64) + 128
    u = np.repeat(uid, lens)
    for lvl, q in [("item", c), ("cat", cat), ("user", u), ("ucat", u * 256 + cat)]:
        keys = S[f"{lvl}_keys"]
        n = lookup(keys, S[f"{lvl}_n"], q)
        y = lookup(keys, S[f"{lvl}_y"], q)
        e = lookup(keys, S[f"{lvl}_e"], q)
        cols[f"{lvl}_n"] = np.log1p(n).astype(np.float32)
        cols[f"{lvl}_y"] = y
        dctr = ((y + K_SMOOTH * gm) / (e + K_SMOOTH)).astype(np.float32)
        cols[f"{lvl}_dctr"] = dctr
        if lvl in ("item", "ucat"):
            cols[f"{lvl}_dctr_rk"] = _feed_rank(dctr, off)
    cols["user_feeds"] = lookup(S["user_feeds_keys"], S["user_feeds_n"], u)
    # --- эмбеддинги: по лентам
    for j in range(P["Vi"].shape[0]):
        cols[f"ipca{j}"] = np.empty(N, np.float32)
    for j in range(P["Vu"].shape[0]):
        cols[f"upca{j}"] = np.empty(N, np.float32)
    for s_ in SOURCES:
        cols[f"h_max_src{s_}"] = np.empty(N, np.float32)
        cols[f"u_src{s_}"] = np.empty(N, np.float32)
    for i in range(t.num_rows):
        a, b = off[i], off[i + 1]
        M = b - a
        ei = C["item_id__embedding_idx"][i]
        X = np.zeros((M, 128), np.float32)
        ok = ei >= 0
        if ok.any():
            X[ok] = E[ei[ok]]
        Xn = normalize(X)
        Z = (Xn - P["mi"]) @ P["Vi"].T
        for j in range(Z.shape[1]):
            cols[f"ipca{j}"][a:b] = Z[:, j]
        un = normalize(C["user_embedding"][i].astype(np.float32))
        zu = (un - P["mu"]) @ P["Vu"].T
        for j in range(len(zu)):
            cols[f"upca{j}"][a:b] = zu[j]
        hs = C["history__event_source"][i]
        hidx = C["history__item_id__embedding_idx"][i]
        H = len(hs)
        hv = hidx >= 0
        Sm = None
        if hv.any():
            Sm = Xn @ normalize(E[hidx[hv]].astype(np.float32)).T
            hsv = hs[hv]
        for s_ in SOURCES:
            m = (hsv == s_) if Sm is not None else None
            cols[f"h_max_src{s_}"][a:b] = Sm[:, m].max(1) if (m is not None and m.any()) else -1.0
            cols[f"u_src{s_}"][a:b] = (hs == s_).mean() if H else 0.0
    tbl = pa.table({k: cols[k] for k in sorted(cols)})
    # проверка выравнивания с основными признаками
    base = pq.read_table(base_file, columns=["feed_id", "item_id"])
    if not (np.array_equal(base.column("feed_id").to_numpy(), tbl.column("feed_id").to_numpy())
            and np.array_equal(base.column("item_id").to_numpy(), tbl.column("item_id").to_numpy())):
        raise RuntimeError(f"Порядок строк не совпал с {base_file}")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(dst).with_suffix(".tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, dst)
    return dst, t.num_rows


def warm_cache(data, split):
    path = Path(data) / split / "item_embeddings" / "data.memmap"
    t0 = time.time()
    with open(path, "rb", buffering=0) as fh:
        while fh.read(64 * 2 ** 20):
            pass
    print(f"  кэш эмбеддингов {split}: {path.stat().st_size / 1e9:.1f} GB за {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--feats", default="feats", type=Path, help="папка основных признаков (02_features.py)")
    ap.add_argument("--name", default="extra1")
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--train-every", type=int, default=16, help="как в 02_features.py")
    ap.add_argument("--train-offset", type=int, default=0, help="как в 02_features.py")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    data = find_root(args.data)
    out = args.feats / args.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Данные: {data}\nОсновные признаки: {args.feats}\nДоп. признаки: {out}", flush=True)
    t0 = time.time()
    stats_path = train_stats(data, args.feats, out, args.train_every, args.train_offset, args.workers)
    pca_path = pca_basis(data, out)
    for split in args.splits.split(","):
        raw = {Path(f).stem: f for f in parts(data, split)}
        jobs = []
        for bf in sorted((args.feats / split).glob("*.parquet")):
            dst = out / split / bf.name
            if not dst.exists():
                jobs.append((str(raw[bf.stem]), split, str(data), str(bf), str(dst)))
        print(f"\n== {split}: файлов к обработке {len(jobs)}", flush=True)
        if not jobs:
            continue
        warm_cache(data, split)
        with Pool(args.workers, initializer=_init_worker, initargs=(str(stats_path), str(pca_path))) as pool:
            for k, (dst, n) in enumerate(pool.imap_unordered(_extra_file, jobs), 1):
                print(f"  {split}: {k}/{len(jobs)} (+{n} лент) t={time.time() - t0:.0f}s", flush=True)
    print(f"\nГотово за {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
