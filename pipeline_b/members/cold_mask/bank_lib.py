"""Общие функции банка: база, выравнивание скоров, NDCG по лентам, бутстрэп по пользователям (5000, seed 7)."""
import hashlib, json, os, shutil
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq

BANK = Path(r'code/bank')
WORK = Path(r'artifacts/bank_work')
SCORES = WORK / 'scores'          # <model>__val.npy / __test.npy (float32, в порядке base_*.parquet), <model>__nd.npy (NDCG по лентам val)
DL = Path(r'artifacts/bank_dl')
SCORES.mkdir(parents=True, exist_ok=True)
VAL_ROWS, VAL_FEEDS, TEST_ROWS, TEST_FEEDS = 1_389_971, 14_423, 2_904_806, 28_595
MIN_FREE_GIB = 58.0


def free_gib(path='.'):
    return shutil.disk_usage(path).free / 2**30


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Base:
    def __init__(self, split):
        b = pl.read_parquet(WORK / f'base_{split}.parquet', columns=['feed_id', 'item_id'] + (['label', 'split'] if split == 'val' else []))
        self.feed = b['feed_id'].to_numpy()
        self.key = (self.feed.astype(np.int64) << 32) | b['item_id'].to_numpy().astype(np.int64)
        assert np.all(np.diff(self.key) > 0)
        self.start = np.r_[0, np.flatnonzero(self.feed[1:] != self.feed[:-1]) + 1]
        self.counts = np.diff(np.r_[self.start, len(self.feed)])
        self.n = len(self.key)
        self.feeds = self.feed[self.start]
        if split == 'val':
            self.y = b['label'].to_numpy().astype(np.float64)
            sp = b['split'].to_numpy()[self.start]
            self.ev_f, self.es_f = sp == 'EVAL', sp == 'ES'


def align(base, df):
    """df: feed_id,item_id,score -> float32 вектор в порядке base; (vec, статус)."""
    f = df['feed_id'].to_numpy().astype(np.int64)
    i = df['item_id'].to_numpy().astype(np.int64)
    k = (f << 32) | i
    s = df['score'].to_numpy().astype(np.float64)
    if len(k) != base.n:
        return None, f'rows {len(k)} != {base.n}'
    if len(np.unique(k)) != len(k):
        return None, 'duplicate keys'
    pos = np.searchsorted(base.key, k)
    pos[pos >= base.n] = 0
    if not np.array_equal(base.key[pos], k):
        return None, 'keys do not match base'
    if not np.isfinite(s).all():
        return None, 'NaN/inf in score'
    out = np.empty(base.n, np.float32)
    out[pos] = s.astype(np.float32)
    return out, 'ok'


def ndcg_per_feed(score, y, start, counts):
    """Полная NDCG по лентам, ничьи пессимистично, лента без позитивов = 1 (как hvz_lib.ndcg_per_feed)."""
    n = len(score)
    feed_ix = np.repeat(np.arange(len(start)), counts)
    order = np.lexsort((y, -np.asarray(score, np.float64), feed_ix))
    pos = np.arange(n) - np.repeat(start, counts)
    dcg = np.add.reduceat(y[order] / np.log2(pos + 2.0), start)
    k = np.add.reduceat(y, start).astype(np.int64)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(counts.max())) + 2.0))]
    out = np.ones(len(start))
    has = k > 0
    out[has] = dcg[has] / cum[k[has]]
    return out


def user_boot(delta, users, draws=5000, seed=7, chunk=200):
    """Парный бутстрэп по пользователям (отношение сумм), как hvz_lib.user_boot."""
    delta = np.asarray(delta, np.float64)
    _, inv = np.unique(users, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    sm = np.bincount(inv, weights=delta, minlength=n)
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for s0 in range(0, draws, chunk):
        ix = rng.integers(0, n, size=(min(chunk, draws - s0), n))
        vals[s0:s0 + len(ix)] = sm[ix].sum(1) / cnt[ix].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(delta.mean()), float(lo), float(hi)
