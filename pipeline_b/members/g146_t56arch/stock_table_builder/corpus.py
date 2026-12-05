"""Build corpus features from out-of-time source days and canonical val/test v1."""
import ctypes
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import polars as pl

from source_stats import HERE, DAY, FIELDS, atomic_json, export, ptr
from own_sources import UserSources, load_user_sources

DATA = Path(os.environ.get('AVITO_DATA', 'data'))
V1 = Path(os.environ.get('AVITO_FEATS', 'feats')) / 'valtest_v1' / 'cache'
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pre'))
from src.data import add_relative, V1_REL_COLS

FEATURES = json.loads((HERE / 'features.json').read_text())
METHODS = ('past', 'crossfit')
LABEL = ['cand_tr', 'pos_tr', 'ctr_tr', 'mean_pos_tr']
HISTORY = [f'{key}_tr_{field}' for key in ('ih', 'ch') for field in FIELDS]
COVIS = [f'covis_tr_{s}' for s in ('sum50', 'max50', 'sum10', 'max10')]
RELATIVE = [f'{col}_{s}' for col in ('ctr_tr', 'covis_tr_sum50') for s in ('rk', 'z', 'dmax')]
LIVE = LABEL + HISTORY + COVIS + RELATIVE
PERIOD = [c for c in FEATURES if c not in LIVE and ('_vt' in c or c.startswith(('cand_', 'pop_')))]
INTRA = [c for c in FEATURES if c not in LIVE + PERIOD]
assert len(LIVE) == 26 and len(PERIOD) == 30 and len(INTRA) == 48
KEYS = ['feed_id', 'item_id', 'cand_idx']
FULL = 'ih_tr_n_full'
RAW = ['feed_id', 'timestamp', 'user_id', 'item_id', 'category_id', 'history__item_id']

def files(split):
    return sorted((DATA / split / 'impressions').glob('*.parquet'))

def dictionary(kind):
    return json.loads((HERE / kind / 'COMPLETE.json').read_text())

def eligible(days, day, method):
    return [d for d in days if d <= day - 4 or (method == 'crossfit' and d >= day + 4)]

def source_days(kind, days):
    return {day: pl.read_parquet(HERE / kind / f'{day}.parquet') for day in days}

def union(parts, columns, size, sparse_ids=None):
    total = np.zeros((size if sparse_ids is None else len(sparse_ids), len(columns)), dtype=np.uint32)
    if sparse_ids is None:
        for part in parts:
            total[part['item_id'].to_numpy()] += part.select(columns).to_numpy()
    else:
        for part in parts:
            ids = part['item_id'].to_numpy()
            ii = np.minimum(ids.searchsorted(sparse_ids), len(ids) - 1)
            ok = ids[ii] == sparse_ids
            total[ok] += part.select(columns).to_numpy()[ii[ok]]
    return total

def source_scale(info, days):
    total = sum(value['feeds'] for value in info['days'].values())
    used = sum(info['days'][str(day)]['feeds'] for day in days)
    return total / used

class Tables:
    def __init__(self, include_dense):
        self.cand = dictionary('candidates')
        self.sparse = dictionary('sparse')
        self.dense = dictionary('dense') if include_dense else None
        self.days = [int(d) for d in self.cand['days']]
        self.size = self.cand['size']
        self.candidates = source_days('candidates', self.days)
        self.hist = source_days('sparse', self.days)
        self.category = {d: pl.read_parquet(HERE / 'sparse' / f'cat-{d}.parquet').select(FIELDS).to_numpy()
                         for d in self.days}
        self.hist_dense = source_days('dense', self.days) if include_dense else {}
        self.pairs = source_days('pairs', self.days)
        self.row_by_item = np.zeros(self.size, np.int32)
        self.lib = ctypes.CDLL(str(HERE / 'aggregate.so'))
        self.lib.query_features.argtypes = (
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, *(ctypes.c_void_p,) * 5,
            ctypes.c_int, ctypes.c_int, *(ctypes.c_void_p,) * 5,
            ctypes.POINTER(UserSources), ctypes.c_float, ctypes.c_bool,
        )
        self.lib.query_features.restype = None
        self.user_buffers, self.user_sources = load_user_sources(files('train'))

    def make_graph(self, days, wanted, scale):
        parts = []
        for day in days:
            part = self.pairs[day]
            if wanted is not None:
                keys = part['pair'].to_numpy()
                left = (keys >> np.uint64(32)).astype(np.int32)
                right = keys.astype(np.int32)
                part = part.filter(pl.Series(wanted[left] | wanted[right]))
            parts.append(part)
        summary = pl.concat(parts).group_by('pair').agg(pl.col('units').sum())
        key = summary['pair'].to_numpy()
        a = (key >> np.uint64(32)).astype(np.int32)
        b = key.astype(np.int32)
        w = summary['units'].to_numpy()
        # Both endpoints and the top-50 ordering come from eligible histories.
        eligible_ab = wanted[a] if wanted is not None else np.ones(len(a), bool)
        eligible_ba = wanted[b] if wanted is not None else eligible_ab
        graph = pl.DataFrame({
            'a': np.concatenate((a[eligible_ab], b[eligible_ba])),
            'b': np.concatenate((b[eligible_ab], a[eligible_ba])),
            'w': np.concatenate((w[eligible_ab], w[eligible_ba])),
        }).sort(['a', 'w', 'b'], descending=[False, True, False])
        graph = graph.group_by('a', maintain_order=True).head(50)
        anchor, counts = np.unique(graph['a'].to_numpy(), return_counts=True)
        offsets = np.r_[0, counts.cumsum()].astype(np.uint32)
        weights = graph['w'].to_numpy().astype(np.float32) * np.float32(scale / 6)
        return anchor, offsets, graph['b'].to_numpy(), weights

    def make_day(self, method, day, ids=None, anchors=None):
        days = eligible(self.days, day, method)
        if not days:
            return None
        sample_scale = source_scale(self.sparse, days)
        all_scale = source_scale(self.cand, days)
        totals = [self.cand['days'][str(d)] for d in days]
        prior = sum(x['click'] for x in totals) / sum(x['cand'] for x in totals)
        wanted = None if anchors is None else np.zeros(self.size, bool)
        if anchors is not None:
            anchors = anchors[(anchors >= 0) & (anchors < self.size)]
            wanted[anchors] = True
        counts = union([self.candidates[d] for d in days], ['cand', 'click', 'position'], self.size, ids)
        hist = union([self.hist[d] for d in days], FIELDS, self.size, ids)
        category = sum(self.category[d] for d in days)
        dense = union([self.hist_dense[d] for d in days], ['n'], self.size, ids) if self.dense else None
        graph = self.make_graph(days, wanted, sample_scale)
        return counts, hist, category, dense, graph, prior, all_scale, sample_scale, ids, day, method

    def materialize_day(self, frame, data):
        result = candidate_keys(frame)
        if data is None:
            cols = LIVE + ([FULL] if self.dense else [])
            return result.with_columns(pl.lit(float('nan'), dtype=pl.Float32).alias(c) for c in cols)
        counts, history, category, dense, graph, prior, all_scale, sample_scale, ids, day, method = data
        items = result['item_id'].to_numpy()
        item_indices = items if ids is None else ids.searchsorted(items)

        histories = frame['history__item_id'].list.head(50)
        flat = histories.explode().drop_nulls().to_numpy()
        hist_lens = histories.list.len().to_numpy()
        lens = frame['item_id'].list.len().to_numpy()
        if len(flat) != hist_lens.sum() or len(items) != lens.sum():
            raise ValueError('Unexpected null item inside candidate/history list')
        users = frame['user_id'].fill_null(0).to_numpy()
        covis = np.zeros((len(result), 4), np.float32)
        own = np.zeros((len(result), 10), np.uint32)
        self.lib.query_features(ptr(covis), ptr(own), len(frame), ptr(lens), ptr(hist_lens),
                                ptr(items), ptr(flat), ptr(users), day, len(graph[0]), *map(ptr, graph),
                                ptr(self.row_by_item), ctypes.byref(self.user_sources), sample_scale / 6,
                                method == 'crossfit')
        impressions = counts[item_indices]
        events = history[item_indices]
        if np.any(own[:, :3] > impressions) or np.any(own[:, 3:9] > events):
            raise ValueError('Same-user correction exceeds corpus counts')
        cand, click, position = (impressions - own[:, :3]).T
        seen = cand > 0
        ctr = ((click * all_scale + 20 * prior) / (cand * all_scale + 20)).astype(np.float32)
        values = {
            'cand_tr': np.where(seen, np.log1p(cand * all_scale), np.nan),
            'pos_tr': np.where(seen, np.log1p(click * all_scale), np.nan),
            'ctr_tr': np.where(seen, ctr, np.nan),
            'mean_pos_tr': np.divide(position, cand, where=seen, out=np.full(len(items), np.nan, np.float64)),
        }
        values.update(zip(HISTORY[:6], np.log1p((events - own[:, 3:9]).T * sample_scale)))
        cats = frame['category_id'].explode().to_numpy().astype(np.int16) + 128
        values.update(zip(HISTORY[6:], np.log1p(category[cats].T * sample_scale)))
        if dense is not None:
            counts_dense = dense[item_indices, 0]
            if np.any(own[:, 9] > counts_dense):
                raise ValueError('Same-user correction exceeds dense history counts')
            values[FULL] = np.log1p((counts_dense - own[:, 9]) * all_scale)
        values.update(zip(COVIS, covis.T))
        result = result.with_columns(pl.Series(col, x.astype(np.float32)) for col, x in values.items())
        return add_relative(result, ['ctr_tr', 'covis_tr_sum50']).cast({col: pl.Float32 for col in RELATIVE})

def candidate_keys(frame):
    return frame.select([c for c in ('feed_id', 'timestamp', 'source_row', 'item_id') if c in frame.columns]).with_columns(
        pl.int_ranges(0, pl.col('item_id').list.len()).alias('cand_idx')
    ).explode('item_id', 'cand_idx')

def valtest_frames(split, include_dense=False):
    dense = None
    if include_dense:
        inf = dictionary('dense')
        dense = union(source_days('dense', [int(d) for d in inf['days']]).values(),
                      ['n'], inf['size'])[:, 0]
    for path in files(split):
        raw = pl.read_parquet(path, columns=['feed_id', 'timestamp', 'item_id']).sort('feed_id')
        cache = pl.read_parquet(V1 / split / 'v1' / path.name,
                                columns=KEYS + [c for c in LIVE + PERIOD if c not in RELATIVE and
                                                c not in [f'{k}_{s}' for k in V1_REL_COLS for s in ('rk','z','dmax')]])
        cache = cache.sort('feed_id', 'cand_idx')
        ref = candidate_keys(raw)
        if not cache.select(KEYS).cast(ref.select(KEYS).schema).equals(ref.select(KEYS)):
            raise ValueError(f'v1 row alignment: {path}')
        cache = cache.with_columns(ref['timestamp']).with_columns(
            pl.when(pl.col('cand_tr') > 0).then(pl.col(c)).otherwise(None).alias(c) for c in LABEL)
        cache = add_relative(cache, V1_REL_COLS)
        if dense is not None:
            ix = cache['item_id'].to_numpy()
            known = ix < len(dense)
            value = np.zeros(len(ix), np.float32)
            value[known] = np.log1p(dense[ix[known]]).astype(np.float32)
            cache = cache.with_columns(pl.Series(FULL, value))
        yield path, cache

def sample_query():
    rng = np.random.default_rng(20261118)
    frames = []
    for path in files('train'):
        raw = pl.read_parquet(path, columns=RAW)
        frame = raw[sorted(rng.choice(len(raw), 16, replace=False))]
        frames.append(frame)
    return pl.concat(frames).with_columns((pl.col('timestamp') // DAY).alias('day')).partition_by('day', as_dict=True)
