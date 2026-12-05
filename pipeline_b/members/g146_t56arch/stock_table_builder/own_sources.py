"""Read compact raw buffers once for same-user future exclusion."""
import ctypes
import json

import numpy as np
import polars as pl

from source_stats import HERE, DAY, ptr, select_history_files

class UserSources(ctypes.Structure):
    fields = ('user_ends', 'by_user', 'days', 'sparse', 'cand_off', 'hist_off',
              'candidates', 'targets', 'positions', 'history', 'events')
    _fields_ = [('user_count', ctypes.c_int64), *[(name, ctypes.c_void_p) for name in fields]]

def load_user_sources(paths):
    chronology = json.loads((HERE / 'chronology.json').read_text())['train']
    sparse_paths = set(select_history_files(paths))
    n, c = chronology['feeds'], chronology['candidates']
    dense_meta = json.loads((HERE / 'dense' / 'COMPLETE.json').read_text())
    history_items = sum(x['n'] for x in dense_meta['days'].values())
    # The scan counts nonnull events. Allow null sentinels if present in a raw history list.
    h = max(history_items + 1, int(history_items * 1.005))
    v = {
        'days': np.empty(n, np.int32), 'sparse': np.empty(n, np.uint8),
        'cand_off': np.zeros(n+1, np.int64), 'hist_off': np.zeros(n+1, np.int64),
        'candidates': np.empty(c, np.int32), 'targets': np.empty(c, np.int8),
        'positions': np.empty(c, np.int16), 'history': np.empty(h, np.int32), 'events': np.zeros(h, np.int8),
    }
    users = np.empty(n, np.int32)
    feed = cand = hist = 0
    for i, path in enumerate(paths, 1):
        is_sparse = path in sparse_paths
        cols = ['timestamp', 'user_id', 'item_id', 'target', 'pos', 'history__item_id']
        if is_sparse:
            cols.append('history__event_type')
        frame = pl.read_parquet(path, columns=cols)
        next_feed = feed + len(frame)
        users[feed:next_feed] = frame['user_id'].fill_null(0).to_numpy()
        v['days'][feed:next_feed] = (frame['timestamp'] // DAY).to_numpy()
        v['sparse'][feed:next_feed] = is_sparse
        lens = frame['item_id'].list.len().to_numpy()
        assert (lens > 0).all()
        v['cand_off'][feed+1:next_feed+1] = cand + lens.cumsum(dtype=np.int64)
        next_cand = cand + int(lens.sum())
        for col, dest in [('item_id','candidates'), ('target','targets'), ('pos','positions')]:
            v[dest][cand:next_cand] = frame[col].explode().to_numpy()
        lens = frame['history__item_id'].list.len().fill_null(0).to_numpy()
        v['hist_off'][feed+1:next_feed+1] = hist + lens.cumsum(dtype=np.int64)
        next_hist = hist + int(lens.sum())
        frame = frame.filter(pl.Series(lens > 0))
        v['history'][hist:next_hist] = frame['history__item_id'].explode().fill_null(-1).to_numpy()
        if is_sparse:
            v['events'][hist:next_hist] = frame['history__event_type'].explode().fill_null(0).to_numpy()
        feed, cand, hist = next_feed, next_cand, next_hist
        if i % 128 == 0:
            print('same-user index', i, '/', len(paths), flush=True)
    assert (feed, cand) == (n, c) and hist >= history_items
    count = np.bincount(users)
    v['user_ends'] = np.r_[0, count.cumsum()]
    v['by_user'] = np.argsort(users, kind='stable').astype(np.int32)
    return v, UserSources(len(count), *[ptr(v[name]) for name in UserSources.fields])
