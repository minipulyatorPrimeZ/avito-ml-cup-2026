"""Общие функции: чтение данных, эмбеддинги, метрика NDCG (как у организаторов)."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def find_root(p):
    """Папка, внутри которой лежат train/ val/ test/ (ищем в p и на 2 уровня ниже)."""
    p = Path(p).expanduser().resolve()
    cands = [p] + ([d for d in p.iterdir() if d.is_dir()] if p.is_dir() else [])
    for d in list(cands[1:]):
        try:
            cands += [x for x in d.iterdir() if x.is_dir()]
        except OSError:
            pass
    for d in cands:
        if all((d / s / "impressions").is_dir() and (d / s / "item_embeddings" / "data.meta").is_file()
               for s in ("train", "val", "test")):
            return d
    raise SystemExit(f"Не нашёл train/ val/ test/ в {p}. Укажите --data \"D:\\путь\\к\\competition\"")


def parts(data, split):
    return sorted((Path(data) / split / "impressions").glob("part-*.parquet"))


def load_emb(data, split):
    d = Path(data) / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta.get("order", "C"))


class L:
    """Плоское представление list-колонки: L[i] -> numpy-срез i-й строки."""

    def __init__(self, arr):
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        self.off = arr.offsets.to_numpy().astype(np.int64)
        self.val = arr.values.to_numpy(zero_copy_only=False)

    def __getitem__(self, i):
        return self.val[self.off[i]:self.off[i + 1]]

    def lens(self):
        return np.diff(self.off)

    def flat(self):
        return self.val[self.off[0]:self.off[-1]]


def col(b, name):
    i = b.schema.get_field_index(name)
    return None if i < 0 else b.column(i)


def ndcg_per_feed(feed, score, target, k=None):
    """Векторизованный NDCG по лентам. Ничьи пессимистичные (негатив раньше позитива),
    лента без позитивов = 1. Совпадает с calculate_metrics.py организаторов."""
    feed = np.asarray(feed)
    score = np.asarray(score, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    order = np.lexsort((target, -score, feed))
    f, t = feed[order], target[order]
    start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(f)]))
    rank = np.arange(len(f)) - start[gid]
    disc = 1.0 / np.log2(rank + 2.0)
    if k is not None:
        disc = np.where(rank < k, disc, 0.0)
    dcg = np.bincount(gid, weights=t * disc)
    npos = np.bincount(gid, weights=t).astype(np.int64)
    n = np.diff(np.r_[start, len(f)])
    lim = npos if k is None else np.minimum(npos, k)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]
    idcg = cum[lim]
    res = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 1.0)
    return f[start], res


def ndcg(feed, score, target, k=None):
    return float(ndcg_per_feed(feed, score, target, k)[1].mean())


# --------------------------------------------------------------------------- прогресс
import time as _time


def lgb_heartbeat(log, label, every=180):
    """Callback LightGBM: строка в лог не реже раза в `every` секунд (итерация, val, прошло)."""
    st = {"t0": _time.time(), "t": _time.time()}

    def cb(env):
        now = _time.time()
        if now - st["t"] >= every:
            st["t"] = now
            r = env.evaluation_result_list
            v = f", val {r[0][2]:.5f}" if r else ""
            log(f"  {label() if callable(label) else label}: итерация {env.iteration + 1}{v}, "
                f"прошло {(now - st['t0']) / 60:.1f} мин")
    cb.order = 40
    return cb


class Eta:
    """Оценка оставшегося времени по числу сделанных шагов."""

    def __init__(self, total):
        self.total, self.t0 = total, _time.time()

    def __call__(self, done):
        el = _time.time() - self.t0
        left = el / max(done, 1e-9) * (self.total - done)
        return f"{done}/{self.total}, прошло {el / 60:.0f} мин, осталось ~{left / 60:.0f} мин"
