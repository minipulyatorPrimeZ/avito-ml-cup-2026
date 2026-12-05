"""Attach the corpus table to the existing D29 loader, snapshots and K1."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import textwrap
from types import SimpleNamespace

import numpy as np
import polars as pl

HOME_DIR = Path(__file__).resolve().parent
ROOT = HOME_DIR.parent if HOME_DIR.name == 'execution' else HOME_DIR
# Paths (pipeline B cleanup): environment variables with relative defaults.
#   AVITO_TAB_TABLE  - stock TAB table dir (table/ produced by the table builder; its parent holds candidates/)
#   AVITO_CACHE      - avito-code cache root: <cache>/train/v0/<part>.parquet, <cache>/{val,test}/v1/<part>.parquet
#   AVITO_TAB_ENCODING - TAB53n (numeric restore of zero impressions) or TAB53z; default: file ROOT/ENCODING
_FEATS = Path(os.environ.get('AVITO_FEATS', 'feats'))
_CACHE = Path(os.environ.get('AVITO_CACHE', 'cache'))
TABLE = Path(os.environ.get('AVITO_TAB_TABLE', str(_FEATS / 'tab' / 'table')))
V0 = _CACHE / 'train' / 'v0'
KEYS = ['feed_id', 'item_id', 'cand_idx']
NUMERIC = (os.environ.get('AVITO_TAB_ENCODING') or (ROOT / 'ENCODING').read_text()).strip() == 'TAB53n'
IMPRESSION_COLS = ['cand_tr', 'pos_tr', 'ctr_tr', 'mean_pos_tr']
TRAIN_RELATIVE = ['ctr_tr', 'covis_tr_sum50']
FEATURE_SOURCE = ROOT / 'src' / 'data.py'
_feature_data = None

def feature_data():
    global _feature_data
    if _feature_data is None:
        spec = importlib.util.spec_from_file_location('tabpre_stock_features', FEATURE_SOURCE)
        _feature_data = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_feature_data)
    return _feature_data

def enabled():
    return os.environ.get('TABPRE_ENABLED', '1') != '0'

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def file_data():
    m = json.loads((TABLE / 'MANIFEST.json').read_text())
    if sha(TABLE / 'tabpre_norm.json') != m['norm_sha256']:
        raise ValueError('Tabpre normalization digest mismatch')
    norm = json.loads((TABLE / 'tabpre_norm.json').read_text())
    return m, norm

def one_replace(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f'Student package changed: {old}')
    return code.replace(old, new)

def patch_function(fn, edits, additions):
    code = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        code = one_replace(code, old, new)
    namespace = dict(fn.__globals__, **additions)
    exec(compile(code, inspect.getfile(fn), 'exec'), namespace)
    return namespace[fn.__name__]

def adjust_norm(old, features, fitted):
    mean, std = np.asarray(old['mean'], np.float32).copy(), np.asarray(old['std'], np.float32).copy()
    for name, (center, scale) in fitted.items():
        idx = features.index(name)
        mean[idx], std[idx] = center, scale
    return dict(old, mean=mean.tolist(), std=std.tolist())

def key_digest(feed_ids, item_ids):
    h = hashlib.sha256()
    for keys in feed_ids, item_ids:
        h.update(np.asarray(keys, dtype='<i8').tobytes())
    return h.hexdigest()

def align_existing(cache, ds):
    raw_keys = ds.raw.select('feed_id', 'item_id').with_columns(
        pl.int_ranges(0, pl.col('item_id').list.len()).alias('cand_idx')
    ).explode('item_id', 'cand_idx')
    if not cache.select(KEYS).cast(raw_keys.schema).equals(raw_keys):
        raise ValueError('Tabpre cache does not match the model candidate order')

def train_priors():
    source_days = json.loads((TABLE / 'source_days.json').read_text())
    complete = TABLE.resolve().parent / 'candidates' / 'COMPLETE.json'
    totals = json.loads(complete.read_text())['days']
    return {int(day): sum(totals[str(d)]['click'] for d in sources) /
            sum(totals[str(d)]['cand'] for d in sources)
            for day, sources in source_days.items() if sources}


PRIORS = train_priors() if NUMERIC else {}


def restore_numeric(frame, raw):
    day = raw['timestamp'] // 86400
    prior = day.replace_strict(PRIORS, default=None, return_dtype=pl.Float32)
    rows = prior.repeat_by(raw['item_id'].list.len()).explode().alias('__prior')
    frame = frame.with_columns(rows)
    missing = pl.col('__prior').is_not_null() & ~pl.col('cand_tr').is_finite().fill_null(False)
    return frame.with_columns(
        pl.when(missing).then(pl.lit(0, dtype=pl.Float32)).otherwise(pl.col('cand_tr')).alias('cand_tr'),
        pl.when(missing).then(pl.lit(0, dtype=pl.Float32)).otherwise(pl.col('pos_tr')).alias('pos_tr'),
        pl.when(missing).then(pl.col('__prior')).otherwise(pl.col('ctr_tr')).alias('ctr_tr'),
    ).drop('__prior')


def train_frame(rt, path, ds, manifest):
    live, corpus_cols = manifest['train_live'], manifest['train_physical'][:-1]
    stock = feature_data()
    intra_cols = [col for col in stock.REL_COLS if col in live]
    intra_relative = [f'{c}_{s}' for c in intra_cols for s in ('rk', 'z', 'dmax')]
    base = [c for c in live if c not in corpus_cols + intra_relative and
            c not in [f'{k}_{s}' for k in TRAIN_RELATIVE for s in ('rk','z','dmax')]]
    v0 = pl.read_parquet(V0 / path.name, columns=KEYS + base)
    src = TABLE / 'train' / path.name
    receipt = manifest['train'][path.name]
    if len(v0) != receipt['rows'] or sha(src) != receipt['sha256']:
        raise ValueError(f'Invalid tabpre sidecar: {src}')
    # v0 and the compact sidecar use the full raw row order. The D loader
    # then drops target-negative feeds in both the stock and tabular arms.
    v0_feeds = v0['feed_id'].filter(v0['cand_idx'] == 0)
    if key_digest(v0_feeds.to_numpy(), v0['item_id'].to_numpy()) != receipt['keys_sha256']:
        raise ValueError(f'v0/corpus row order differs: {path}')
    corpus = pl.read_parquet(src, columns=corpus_cols)
    keep = v0['feed_id'].is_in(ds.raw['feed_id'].implode())
    df = pl.concat([v0, corpus], how='horizontal').filter(keep)
    align_existing(df, ds)
    if NUMERIC:
        df = restore_numeric(df, ds.raw)
    return stock.add_relative(df, intra_cols + TRAIN_RELATIVE)

def put_matrix(ds, frame, mean, std, active):
    """Encode once per shard, keeping the native value/indicator tensor layout."""
    nf = len(ds.feats)
    centers = np.asarray(mean, np.float32)
    scales = np.asarray(std, np.float32)
    packed = np.zeros((nf * 2, len(frame)), np.float32)
    for i, name in enumerate(ds.feats):
        if name not in active:
            continue
        column = frame[name].to_numpy().astype(np.float32, copy=False)
        ok = np.isfinite(column)
        values = packed[i]
        np.subtract(column, centers[i], out=values, where=ok)
        np.divide(values, scales[i], out=values, where=ok)
        packed[nf+i] = ~ok
    ds.tabpre_values = np.ascontiguousarray(packed.T)

def patched_batch(nh):
    old = nh.FeedData.batch
    nh.FeedData.batch = patch_function(old, [
        ('    if self.x is not None:\n',
         '    if getattr(self, "tabpre_values", None) is not None:\n'
         '        x[rows, cols, :2*f] = self.tabpre_values[flat]\n'
         '    elif self.x is not None:\n'),
    ], {})
    return old

def snapshot_frame(rt, path, ds, split, manifest):
    spec = manifest[split][path.name]
    table_path = TABLE / split / path.name
    if sha(table_path) != spec['sha256']:
        raise ValueError(f'Invalid {split} corpus table: {path}')
    corpus = pl.read_parquet(table_path)
    v1_path = _CACHE / split / 'v1' / path.name
    intra = [c for c in manifest['train_live'] if c not in corpus.columns and
             not c.endswith(('_rk', '_z', '_dmax'))]
    if NUMERIC:
        intra += IMPRESSION_COLS
        corpus = corpus.drop(IMPRESSION_COLS)
    data = pl.read_parquet(v1_path, columns=KEYS + intra).sort('feed_id', 'cand_idx')
    align_existing(data, ds)
    align_existing(corpus, ds)
    frame = data.hstack(corpus.drop(KEYS))
    stock = feature_data()
    return stock.add_relative(frame, stock.REL_COLS)

def attach_train(rt, ds, path, inputs):
    manifest, norm = inputs['tabpre_manifest'], inputs['norm']
    frame = train_frame(rt, path, ds, manifest)
    put_matrix(ds, frame, norm['mean'], norm['std'], set(manifest['train_live']))
    return ds

def read_train_matrix(rt, path, feats, inputs):
    columns = ['feed_id', 'item_id', 'target'] + (['timestamp'] if NUMERIC else [])
    raw = pl.read_parquet(path, columns=columns).filter(
        pl.col('target').list.sum() > 0
    )
    ds = SimpleNamespace(raw=raw, feats=feats)
    attach_train(rt, ds, path, inputs)
    digest = key_digest(raw['feed_id'].to_numpy(), raw['item_id'].explode().to_numpy())
    return digest, ds.tabpre_values

def use_train_matrix(ds, prepared):
    digest, values = prepared
    if digest != key_digest(ds.raw['feed_id'].to_numpy(), ds.raw['item_id'].explode().to_numpy()):
        raise ValueError('Teacher loader and prefetched table have different keys')
    ds.tabpre_values = values
    return ds

def next_shard(trainer):
    epoch, index = trainer.state['epoch'], trainer.state['file']
    order = trainer.epoch_orders[epoch]
    if index + 1 < len(order):
        source = order[index + 1]
    elif epoch + 1 < len(trainer.epoch_orders):
        source = trainer.epoch_orders[epoch + 1][0]
    else:
        return None
    return trainer.inputs['files'][source]

def prefetch_loader(rt, trainer, loader, pool):
    """The first sidecar overlaps native loading. Subsequent ones overlap the current shard."""
    pending = None
    def load(path, embeddings, feats):
        nonlocal pending
        if pending is None:
            pending = (path, pool.submit(read_train_matrix, rt, path, feats, trainer.inputs))
        expected, future = pending
        if expected != path:
            raise ValueError(f'Prefetch cursor went from {expected} to {path}')
        ds = use_train_matrix(loader(path, embeddings, feats), future.result())
        following = next_shard(trainer)
        pending = ((following, pool.submit(read_train_matrix, rt, following, feats, trainer.inputs))
                   if following is not None else None)
        return ds
    return load


def install_pre(rt):
    if not enabled():
        return
    import snapshot
    native_inputs, native_loader, native_run = rt.prepare_inputs, rt.load_train_file, rt.Trainer.run
    manifest, fitted = file_data()
    patched_batch(rt.nh)

    def prepare_inputs(recipe=None):
        inputs = native_inputs(recipe)
        if manifest['features'] != inputs['feats'] or set(manifest['train']) != {p.name for p in inputs['files']}:
            raise ValueError('Tabpre table and D release inventory differ')
        inputs['norm'] = adjust_norm(inputs['norm'], inputs['feats'], fitted)
        inputs['tabpre_manifest'] = manifest
        inputs['data_fingerprint'] += ':' + sha(TABLE / 'MANIFEST.json') + ':' + sha(Path(__file__)) + ':' + sha(FEATURE_SOURCE) + ':' + ('TAB53n' if NUMERIC else 'TAB53z')
        inputs['format'] += '; tabpre value/indicator blocks (74 active features)'
        return inputs

    def run(self, loader=native_loader, **kwargs):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='tabpre-read') as pool:
            load = prefetch_loader(rt, self, loader, pool)
            return native_run(self, loader=load, **kwargs)

    def prepare_snapshot(ds, path, split, inputs):
        features = snapshot_frame(rt, path, ds, split, inputs['tabpre_manifest'])
        norm = inputs['norm']
        put_matrix(ds, features, norm['mean'], norm['std'], set(manifest['train_live']))

    rt.prepare_inputs = prepare_inputs
    rt.Trainer.run = run
    setup_line = next(
        line for line in inspect.getsource(snapshot.predict).splitlines()
        if line.lstrip().startswith('ds._prep(); ids=np.argsort')
    )
    indent = setup_line[:len(setup_line) - len(setup_line.lstrip())]
    snapshot.predict = patch_function(snapshot.predict, [
        (setup_line, indent + 'tabpre_snapshot(ds, path, split, trainer.inputs)\n' + setup_line)
    ], {'tabpre_snapshot': prepare_snapshot})
    return prepare_inputs

def zero_period(model, features, period):
    """Preserve both weights per active feature and mask on the model's device."""
    import torch
    nf = len(features)
    numeric = model.numeric.weight
    first = model.mlp[0].weight
    assert model.nf == nf and first.shape[1] >= 448 + 2 * nf
    invert = torch.tensor([f in period for f in features], dtype=torch.bool, device=numeric.device)
    mask = torch.cat((invert, invert))
    with torch.no_grad():
        numeric[:, :2 * nf].masked_fill_(mask, 0)
        first[:, 448:448 + 2 * nf].masked_fill_(mask.to(first.device), 0)

def install_ft(engine):
    if not enabled():
        return
    manifest, fitted = file_data()
    features = manifest['features']
    live, period = set(manifest['train_live']), set(manifest['unavailable_pre'])
    keep = np.asarray([c in live for c in features])
    scope = engine.nh.run.__globals__
    norm = adjust_norm(engine.a2.ACTIVE['norm'], features, fitted)
    if norm['features'] != features:
        raise ValueError('K1 feature ordering differs from PRE')
    engine.a2.ACTIVE['norm'] = norm

    def override_norm(mean, std, saved, feats):
        if saved['a2_normalization'] != norm or feats != features:
            raise ValueError('K1 checkpoint scale differs from the PRE table')
        mean[keep] = np.asarray(norm['mean'], np.float32)[keep]
        std[keep] = np.asarray(norm['std'], np.float32)[keep]
        return mean, std

    def zero_tab(model, nf, recipe):
        if nf != len(features):
            raise ValueError('K1 feature count differs from PRE')
        zero_period(model, features, period)

    native = engine.data.load_cached
    replace = ['cand_tr', 'pos_tr', 'ctr_tr', 'mean_pos_tr']

    def load_cached(split, n_files=None, cfg=None, relative=True, version='v0'):
        cfg = cfg or engine.data.load_cfg()
        frame = native(split, n_files=n_files, cfg=cfg, relative=relative, version=version)
        if NUMERIC or split not in ('val', 'test') or version != 'v1':
            return frame
        cols = replace + ([f'ctr_tr_{s}' for s in ('rk', 'z', 'dmax')] if relative else [])
        paths = engine.data.part_files(Path(cfg['data_dir']) / split, n_files)
        extras = []
        for path in paths:
            artifact = TABLE / split / path.name
            if sha(artifact) != manifest[split][path.name]['sha256']:
                raise ValueError(f'Invalid tabpre {split} sidecar: {path}')
            extras.append(pl.read_parquet(artifact, columns=KEYS + cols))
        reference = pl.concat(extras).cast({k: frame.schema[k] for k in KEYS})
        joined = frame.drop(cols).join(reference, on=KEYS, how='left', maintain_order='left', validate='1:1')
        if len(joined) != len(frame) or len(reference) != len(frame):
            raise ValueError(f'K1 {split} candidate keys changed')
        if not frame.select(KEYS).sort(KEYS).equals(reference.select(KEYS).sort(KEYS)):
            raise ValueError(f'K1 {split} candidate key sets differ')
        return joined.select(frame.columns)

    engine.data.load_cached = load_cached
    scope['override_norm'] = override_norm
    scope['zero_tab'] = zero_tab
