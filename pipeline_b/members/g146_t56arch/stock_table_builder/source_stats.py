"""Build resumable, day-indexed sufficient statistics from raw train."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TRAIN = Path(os.environ.get('AVITO_DATA', 'data')) / 'train' / 'impressions'
MIN_FREE = 15 * 1024**3
DAY = 86400
FIELDS = ('n', 'e1', 'e2', 'e3', 'e4', 'eo')

def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)

def reserve(needed, path=HERE):
    workspace_floor = 15 * 1024**3
    student_floor = 22 * 1024**3 + 256 * 1024**2
    target = path.resolve()
    in_shmem = target.is_relative_to(Path('/dev/shm'))
    while True:
        workspace_free = shutil.disk_usage(HERE).free
        if in_shmem:
            enough = (workspace_free >= workspace_floor + 8 * 1024**2 and
                      shutil.disk_usage(target).free >= needed + 8 * 1024**3)
        else:
            status = Path(os.environ.get('AVITO_WORK', 'work')) / 'student_v3' / 'STATUS.txt'
            student = status.read_text() if status.is_file() else ''
            done = 'расчёт завершён' in student or 'остановлен' in student
            floor = workspace_floor if done else student_floor
            enough = workspace_free - needed >= floor
        if enough:
            return
        print('Waiting for free storage', target, needed, flush=True)
        time.sleep(60)

def export(path, frame):
    reserve(frame.estimated_size() + 8 * 1024**2, path.parent)
    temporary = path.with_suffix('.tmp')
    frame.write_parquet(temporary, compression='zstd', compression_level=1)
    os.replace(temporary, path)

def ptr(array):
    return None if array is None else ctypes.c_void_p(array.ctypes.data)

def item_range(files):
    maxima = {}
    for path in files:
        metadata = pq.read_metadata(path)
        for index in range(metadata.num_row_groups):
            group = metadata.row_group(index)
            for ci in range(group.num_columns):
                column = group.column(ci)
                key = column.path_in_schema
                if key in ('item_id.list.element', 'history__item_id.list.element'):
                    minima = column.statistics.min
                    assert minima >= 0
                    maxima[key] = max(maxima.get(key, 0), column.statistics.max)
    return max(maxima.values()) + 1

def select_history_files(files):
    indices = np.linspace(0, len(files) - 1, 30).round().astype(int)
    return [files[index] for index in indices]

def build(kind):
    scan = json.loads((HERE / 'chronology.json').read_text())['train']
    files = sorted(TRAIN.glob('*.parquet'))
    assert len(files) == 512
    size = item_range(files)
    days = [value['day'] for value in scan['days']]
    origin = days[0]
    shape = (days[-1] - origin + 1, size)
    if kind == 'sparse':
        files = select_history_files(files)
    root = HERE / kind
    root.mkdir(exist_ok=True)
    done = root / 'COMPLETE.json'
    if done.exists():
        return
    lib = ctypes.CDLL(str(HERE / 'aggregate.so'))
    c_ints = (ctypes.c_int64, ctypes.c_int, ctypes.c_int)
    lib.add_candidates.argtypes = (ctypes.c_void_p, *c_ints, *(ctypes.c_void_p,) * 5)
    lib.add_candidates.restype = None
    lib.add_histories.argtypes = (ctypes.c_void_p, ctypes.c_void_p, *c_ints, *(ctypes.c_void_p,) * 5, ctypes.c_bool)
    lib.add_histories.restype = None
    prefix = 'item_id' if kind == 'candidates' else 'history__item_id'
    fields = ('cand', 'click', 'position') if kind == 'candidates' else (('n',) if kind == 'dense' else FIELDS)
    columns = ('target', 'pos') if kind == 'candidates' else ('history__category_id', 'history__event_type')
    cat = np.zeros((shape[0], 256, 6), np.uint32) if kind == 'sparse' else None
    stats = np.zeros((*shape, len(fields)), np.uint32)
    feed_counts = np.zeros(shape[0], np.int64)
    for fi, path in enumerate(files, 1):
        frame = pl.read_parquet(path, columns=['timestamp', prefix, *columns])
        feed_counts += np.bincount((frame['timestamp'] // DAY).to_numpy() - origin, minlength=shape[0])
        frame = frame.filter(pl.col(prefix).list.len() > 0)
        day = (frame['timestamp'] // DAY).to_numpy()
        lens = frame[prefix].list.len().to_numpy()
        arrays = [frame[c].explode().fill_null(-1 if i == 0 else 0).to_numpy() if i == 0 and prefix.startswith('history') else
                  frame[c].explode().fill_null(0).to_numpy()
                  for i, c in enumerate((prefix, *columns))]
        if len(arrays[0]) != lens.sum() or any(len(x) != len(arrays[0]) for x in arrays[1:]):
            raise ValueError(f'Unaligned list lengths: {path}')
        if kind == 'candidates':
            lib.add_candidates(ptr(stats), size, origin, len(frame), ptr(day), ptr(lens), *map(ptr, arrays))
        else:
            lib.add_histories(ptr(stats), ptr(cat), size, origin, len(frame), ptr(day), ptr(lens), *map(ptr, arrays), kind == 'dense')
        if fi % 32 == 0 or fi == len(files):
            print(kind, fi, '/', len(files), flush=True)
    totals = {}
    for day in days:
        values = stats[day - origin]
        ids = np.flatnonzero(values[:, 0]).astype(np.int32)
        path = root / f'{day}.parquet'
        if not path.exists():
            export(path, pl.DataFrame({'item_id': ids, **dict(zip(fields, values[ids].T))}))
        if cat is not None:
            path = root / f'cat-{day}.parquet'
            if not path.exists():
                export(path, pl.DataFrame({'category_id': np.arange(-128, 128, dtype=np.int16),
                                           **dict(zip(fields, cat[day - origin].T))}))
        totals[str(day)] = {'feeds': int(feed_counts[day - origin]),
                            **dict(zip(fields, values.sum(axis=0, dtype=np.int64).tolist()))}
        print(kind, day, 'items', len(ids), flush=True)
    atomic_json(done, dict(kind=kind, files=[p.name for p in files], size=size, days=totals))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('candidates', 'sparse', 'dense'))
    build(parser.parse_args().kind)
