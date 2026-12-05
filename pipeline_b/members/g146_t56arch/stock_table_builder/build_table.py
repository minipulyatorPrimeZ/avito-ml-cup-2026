"""Materialize the chosen train corpus and matched val/test, with atomic shard receipts."""
import hashlib
import json
import time

import numpy as np
import polars as pl

from corpus import (HERE, RAW, FEATURES, LIVE, PERIOD, INTRA, RELATIVE, KEYS, FULL,
                    Tables, eligible, files, valtest_frames)
from source_stats import DAY, atomic_json, export

ROOT = HERE / 'table'
BASE = [c for c in LIVE if c not in RELATIVE]

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def key_digest(feed_ids, item_ids):
    digest = hashlib.sha256()
    digest.update(np.asarray(feed_ids, dtype='<i8').tobytes())
    digest.update(np.asarray(item_ids, dtype='<i8').tobytes())
    return digest.hexdigest()

def summarize(frame, cols, moments=False):
    values = {}
    for col in cols:
        v = frame[col].to_numpy()
        finite = v[np.isfinite(v)]
        info = [len(v), len(finite), int(np.count_nonzero(finite == 0))]
        if moments:
            x = finite.astype(np.float64)
            info.extend((float(x.sum()), float(np.dot(x, x))))
        values[col] = info
    return values

def done(split, path):
    dest = ROOT / split / path.name
    receipt = dest.with_suffix('.json')
    return dest, receipt

def train(method):
    incomplete = [path for path in files('train') if not all(x.exists() for x in done('train', path))]
    if not incomplete:
        return
    tables = Tables(include_dense=True)
    prepared = {day: tables.make_day(method, day, anchors=None) for day in tables.days}
    atomic_json(ROOT / 'source_days.json', {
        str(day): eligible(tables.days, day, method) for day in tables.days
    })
    for index, path in enumerate(incomplete, 1):
        raw = pl.read_parquet(path, columns=RAW).with_row_index('source_row')
        blocks = []
        for (day,), frame in raw.with_columns((pl.col('timestamp') // DAY).alias('day')).partition_by('day', as_dict=True).items():
            blocks.append(tables.materialize_day(frame, prepared[day]))
        merged = pl.concat(blocks).sort('source_row', 'cand_idx')
        if not merged['item_id'].equals(raw['item_id'].explode()):
            raise ValueError(f'Corpus/ordered raw row mismatch: {path}')
        if not merged['feed_id'].equals(raw['feed_id'].repeat_by(raw['item_id'].list.len()).explode()):
            raise ValueError(f'Feed IDs differ: {path}')
        dest, receipt = done('train', path)
        if not dest.exists():
            export(dest, merged.select(BASE + [FULL]))
        elif not merged.select(BASE + [FULL]).equals(pl.read_parquet(dest)):
            raise ValueError(f'Corpus shard differs on resume: {dest}')
        atomic_json(receipt, {
            'sha256': sha(dest), 'keys_sha256': key_digest(raw['feed_id'].to_numpy(), merged['item_id'].to_numpy()),
            'rows': len(merged), 'feeds': len(raw), 'stats': summarize(merged, LIVE + [FULL], moments=True),
        })
        if index % 8 == 0 or index == 1 or index == len(incomplete):
            print('train table', index, '/', len(incomplete), 'last', path.name, flush=True)

def valtest():
    chrono = json.loads((HERE / 'chronology.json').read_text())
    boundary_ts, boundary_feed = chrono['test']['split_30']
    early = (pl.col('timestamp') < boundary_ts) | (
        (pl.col('timestamp') == boundary_ts) & (pl.col('feed_id') < boundary_feed)
    )
    for split in ('val', 'test'):
        if all(all(x.exists() for x in done(split, path)) for path in files(split)):
            continue
        for path, frame in valtest_frames(split, include_dense=True):
            dest, receipt = done(split, path)
            if dest.exists() and receipt.exists():
                continue
            cols = LIVE + PERIOD + [FULL]
            out = frame.select(KEYS + cols).cast({col: pl.Float32 for col in cols})
            if not dest.exists():
                export(dest, out)
            elif not out.equals(pl.read_parquet(dest)):
                raise ValueError(f'Corpus shard differs on resume: {dest}')
            split_rows = {split: frame} if split == 'val' else {'test_30': frame.filter(early), 'test_70': frame.filter(~early)}
            atomic_json(receipt, {
                'sha256': sha(dest), 'rows': len(frame), 'feeds': frame['feed_id'].n_unique(),
                'stats': {key: summarize(sub, cols) for key, sub in split_rows.items()}
            })
        print('matched', split, flush=True)

def merge_stats(parts, mode, columns):
    sums = {}
    for col in columns:
        rows = [part[col] for part in parts]
        n = [sum(x[i] for x in rows) for i in range(len(rows[0]))]
        sums[col] = dict(rows=n[0], finite=n[1], zero=n[2],
                         missing_pct=100 * (n[0] - n[1]) / n[0], zero_pct=100 * n[2] / n[0])
        if mode:
            avg = n[3] / n[1] if n[1] else 0
            var = n[4] / n[1] - avg**2 if n[1] else 0
            std = max(var, 0)**0.5
            sums[col].update(mean=avg, std=std if std > 1e-6 else 1.0)
    return sums

def finalize(method):
    manifest = {'method': method, 'features': FEATURES, 'train_physical': BASE + [FULL],
                'train_live': INTRA + LIVE, 'unavailable_pre': PERIOD, 'source_days': sha(ROOT / 'source_days.json')}
    groups = {'train': [], 'val': [], 'test_30': [], 'test_70': []}
    for split in ('train', 'val', 'test'):
        receipts = {}
        for src in files(split):
            dest, receipt = done(split, src)
            spec = json.loads(receipt.read_text())
            if sha(dest) != spec['sha256']:
                raise ValueError(f'Digest mismatch: {dest}')
            stats = spec.pop('stats')
            if split == 'train':
                groups[split].append(stats)
            else:
                for name, columns in stats.items():
                    groups[name].append(columns)
            receipts[src.name] = spec
        manifest[split] = receipts
        print(split, len(receipts), sum(x['rows'] for x in receipts.values()), 'rows',
              sum(x['feeds'] for x in receipts.values()), 'feeds', flush=True)
    train = merge_stats(groups['train'], True, LIVE + [FULL])
    for col in PERIOD:
        train[col] = dict(rows=train[LIVE[0]]['rows'], finite=0, zero=0, missing_pct=100, zero_pct=0)
    profiles = {'train': train, **{name: merge_stats(groups[name], False, LIVE + PERIOD + [FULL])
                                   for name in ('val', 'test_30', 'test_70')}}
    atomic_json(ROOT / 'missingness.json', profiles)
    atomic_json(ROOT / 'tabpre_norm.json', {c: [train[c]['mean'], train[c]['std']] for c in LIVE})
    manifest['norm_sha256'] = sha(ROOT / 'tabpre_norm.json')
    atomic_json(ROOT / 'MANIFEST.json', manifest)

def main():
    while not (HERE / 'selection.json').is_file() or not (HERE / 'dense' / 'COMPLETE.json').is_file():
        time.sleep(10)
    method = json.loads((HERE / 'selection.json').read_text())['selected']
    for split in ('train', 'val', 'test'):
        (ROOT / split).mkdir(exist_ok=True, parents=True)
    valtest()
    train(method)
    finalize(method)

if __name__ == '__main__':
    main()
