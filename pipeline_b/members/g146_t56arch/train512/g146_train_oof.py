"""Diagnose g146 train-vs-val parity (Step A) and export full 512 train shards OOF logits (Step B).

Paths come from AVITO_DATA / AVITO_CACHE / AVITO_FEATS / AVITO_RUNS (see ../README.md).
  - Reads ../pre, the PRE run (epoch12_ema.pt), the stock TAB table and the raw data strictly read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for _k in (
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS', 'POLARS_MAX_THREADS', 'NUMEXPR_NUM_THREADS',
    'RAYON_NUM_THREADS', 'POLARS_ASYNC_THREAD_COUNT', 'POLARS_MAX_BLOCKING_THREAD_COUNT',
):
    os.environ[_k] = '1'

_FEATS = Path(os.environ.get('AVITO_FEATS', 'feats'))
_RUNS = Path(os.environ.get('AVITO_RUNS', 'runs'))
_CACHE = Path(os.environ.get('AVITO_CACHE', 'cache'))
HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent / 'pre'
STOCK_TABLE = _FEATS / 't56_stock' / 'table'
DATA_ROOT = Path(os.environ.get('AVITO_DATA', 'data'))
V1_VAL_ROOT = _FEATS / 'valtest_v1' / 'cache'
WORK_ROOT = _RUNS / 'g146_train512'

CKPT_PATH = _RUNS / 'g146_pre' / 'ckpt' / 'snapshots' / 'epoch12_ema.pt'
REF_VAL_PATH = _RUNS / 'g146_pre' / 'out' / 'pred' / 'epoch12_ema_val.parquet'
LASTVAL_MASK_PATH = _FEATS / 'release' / 'lastval_mask.parquet'
V0_MANIFEST_PATH = _CACHE / 'train' / 'v0' / 'V0_MANIFEST.json'

# Must be set before importing tabpre_runtime
os.environ['TAB38_TABLE'] = str(STOCK_TABLE)
os.environ['TAB38_V0'] = str(_CACHE / 'train' / 'v0')
os.environ['TAB38_V1'] = str(V1_VAL_ROOT)
os.environ['TABPRE_ENABLED'] = '1'

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(HERE / 'native_gleb_v3'))
sys.path.insert(0, str(HERE / 'native_gleb_v3' / 'vendor'))

import arch_g146 as arch  # noqa: E402
from model import T3Model  # noqa: E402
from src import data as vendor_data, nn_hist as nh  # noqa: E402
import tabpre_runtime as tabpre  # noqa: E402

_stock_spec = importlib.util.spec_from_file_location('stock_src_data', CODE_ROOT / 'src' / 'data.py')
stock_data = importlib.util.module_from_spec(_stock_spec)
_stock_spec.loader.exec_module(stock_data)

DIAG_SHARDS = [0, 64, 128, 192, 256, 320, 384, 448, 511]
EXPECTED_TRAIN_ROWS = 246_745_836
MAX_SINGLE_PARQUET_BYTES = 1_950_000_000
VAL_ALL_REF = 0.39317585
VAL_EVAL_REF = 0.39261862

# Patch nh.FeedData.batch identically to tabpre_runtime.patched_batch
tabpre.patched_batch(nh)


def log(msg: str):
    ts = time.strftime('%Y-%m-%dT%H:%M:%S')
    print(f'{ts} {msg}', flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ndcg_both_per_feed(feed_id: np.ndarray, target: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (unique_feed_ids, full_ndcg, ndcg_at_10) matching exact pessimistic tie breaking."""
    feed_id = np.asarray(feed_id)
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(feed_id, kind='stable')
    f, t, s = feed_id[order], target[order], score[order]
    bounds = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]
    max_len = int(np.max(np.diff(bounds))) if len(f) else 0
    disc = 1.0 / np.log2(np.arange(max_len) + 2)
    out_full = np.empty(len(bounds) - 1, dtype=np.float64)
    out_10 = np.empty(len(bounds) - 1, dtype=np.float64)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        lab = t[a:b]
        ideal_n = int(lab.sum())
        if ideal_n == 0:
            out_full[i] = 1.0
            out_10[i] = 1.0
            continue
        ranked = lab[np.lexsort((lab, -s[a:b]))]
        out_full[i] = np.dot(ranked, disc[: b - a]) / disc[:ideal_n].sum()
        k = min(10, b - a)
        out_10[i] = np.dot(ranked[:k], disc[:k]) / disc[: min(10, ideal_n)].sum()
    return f[bounds[:-1]], out_full, out_10


def ndcg_per_feed(feed_id: np.ndarray, target: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact competition metric matching pkg4070_d29_ft/native/src/metric.py."""
    ids, out_full, _ = ndcg_both_per_feed(feed_id, target, score)
    return ids, out_full


def encode_tabpre_matrix(frame: pl.DataFrame, features: list[str], mean: np.ndarray,
                         std: np.ndarray, pre_live: set[str]) -> np.ndarray:
    """Exact TAB53z encoding matching full_pre_t56v3 + tabpre_runtime.put_matrix."""
    nf = len(features)
    packed = np.zeros((nf * 2, len(frame)), np.float32)
    for i, name in enumerate(features):
        if name not in pre_live:
            continue
        col = frame[name].to_numpy().astype(np.float32, copy=False)
        ok = np.isfinite(col)
        vals = packed[i]
        np.subtract(col, mean[i], out=vals, where=ok)
        np.divide(vals, std[i], out=vals, where=ok)
        packed[nf + i] = ~ok
    return np.ascontiguousarray(packed.T)


def load_model_and_config(device: torch.device):
    profile = json.loads((CODE_ROOT / 'PROPOSED_512x12.json').read_bytes())
    pre_live = set(profile['pre_live_corpus'])
    manifest, _ = tabpre.file_data()
    assert len(pre_live) == 26
    assert manifest['features'] == profile['features'] and len(manifest['features']) == 104

    state = torch.load(CKPT_PATH, map_location='cpu', weights_only=True)
    assert state['epochs'] == 12
    assert state['features'] == manifest['features']
    norm = state['a2_normalization']
    mean = np.asarray(norm['mean'], np.float32)
    std = np.asarray(norm['std'], np.float32)

    cfg = arch.load_cfg(CODE_ROOT / 'ARCH.json')
    model = T3Model(nf=len(manifest['features']), common=True, balance=True)
    arch.upgrade(model, ('x01', 'x02', 'x03'), cfg)
    model.load_state_dict(state['state_dict'], strict=True)
    del state
    model = model.to(device).eval()

    embeddings = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            embeddings.append(dict(
                name=name,
                num_embeddings=int(mod.num_embeddings),
                embedding_dim=int(mod.embedding_dim),
                padding_idx=mod.padding_idx,
                numel=int(mod.weight.numel()),
            ))
    id_emb = [e for e in embeddings if e['num_embeddings'] > 257 or 'item' in e['name'] or 'user' in e['name']]
    return dict(
        model=model,
        features=manifest['features'],
        pre_live=pre_live,
        mean=mean,
        std=std,
        manifest=manifest,
        embeddings=embeddings,
        id_emb=id_emb,
        nparams=sum(p.numel() for p in model.parameters()),
    )


def prepare_val_shard(path: Path, ctx: dict):
    raw = pl.read_parquet(path).sort('feed_id')
    ds = nh.FeedData.__new__(nh.FeedData)
    ds.raw = raw
    ds.feats = ctx['features']
    ds.common = True
    ds.x = None
    ds.pos_tower = False
    ds.lens = raw['item_id'].list.len().to_numpy().astype(np.int64)
    ds.offset = np.r_[0, np.cumsum(ds.lens)]
    ds.cidx = raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
    ds.cat = raw['category_id'].explode().to_numpy().astype(np.int64)
    ds.common_x = raw.select([pl.col(f'f{i}').explode() for i in range(1, 6)]).cast(pl.Float32).to_numpy()
    ds.emb = vendor_data.open_embeddings(DATA_ROOT / 'val')
    frame = tabpre.snapshot_frame(None, path, ds, 'val', ctx['manifest'])
    ds.tabpre_values = encode_tabpre_matrix(frame, ctx['features'], ctx['mean'], ctx['std'], ctx['pre_live'])
    ds.frame = raw.select('feed_id', 'item_id').with_columns(
        pl.int_ranges(0, pl.col('item_id').list.len()).alias('cand_idx')
    ).explode(['item_id', 'cand_idx']).with_columns(
        pl.col('feed_id').cast(pl.Int32),
        pl.col('item_id').cast(pl.Int32),
        pl.col('cand_idx').cast(pl.Int64),
    )
    ds._prep()
    return ds


def prepare_train_shard(raw_path: Path, ctx: dict):
    t0 = time.monotonic()
    cols = [
        'feed_id', 'item_id', 'category_id', 'target', 'item_id__embedding_idx',
        'user_embedding', 'history__item_id__embedding_idx', 'history__category_id',
        'history__event_type', 'history__event_source',
    ] + [f'f{i}' for i in range(1, 6)]
    raw = pl.read_parquet(raw_path, columns=cols, parallel='none')
    tbl_path = STOCK_TABLE / 'train' / raw_path.name
    # All 20 base pre_live corpus columns reside in table/train; the remaining 6 are ctr_tr_* and covis_tr_sum50_*
    tbl_cols = [c for c in ctx['pre_live'] if not c.endswith(('_rk', '_z', '_dmax'))]
    tbl = pl.read_parquet(tbl_path, columns=tbl_cols, parallel='none')

    lens = raw['item_id'].list.len().to_numpy().astype(np.int64)
    total_rows = int(lens.sum())
    if len(tbl) != total_rows:
        raise ValueError(f'{raw_path.name}: table rows {len(tbl)} != raw rows {total_rows}')

    feed_rep = np.repeat(raw['feed_id'].to_numpy().astype(np.int32), lens)
    rel_in = pl.DataFrame({
        'feed_id': feed_rep,
        'ctr_tr': tbl['ctr_tr'],
        'covis_tr_sum50': tbl['covis_tr_sum50'],
    })
    rel_out = stock_data.add_relative(rel_in, ['ctr_tr', 'covis_tr_sum50'])
    rel_only = rel_out.drop(['feed_id', 'ctr_tr', 'covis_tr_sum50'])
    feat_df = pl.concat([tbl, rel_only], how='horizontal')
    tabpre_values = encode_tabpre_matrix(feat_df, ctx['features'], ctx['mean'], ctx['std'], ctx['pre_live'])
    del rel_in, rel_out, rel_only, feat_df, tbl

    ds = nh.FeedData.__new__(nh.FeedData)
    ds.raw = raw
    ds.feats = ctx['features']
    ds.common = True
    ds.x = None
    ds.pos_tower = False
    ds.lens = lens
    ds.offset = np.r_[0, np.cumsum(lens)]
    ds.cidx = raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
    ds.cat = raw['category_id'].explode().to_numpy().astype(np.int64)
    ds.common_x = raw.select([pl.col(f'f{i}').explode() for i in range(1, 6)]).cast(pl.Float32).to_numpy()
    ds.tabpre_values = tabpre_values

    ds.frame = pl.DataFrame({
        'feed_id': feed_rep,
        'item_id': raw['item_id'].explode().cast(pl.Int32).to_numpy(),
        'target': raw['target'].explode().cast(pl.Int8).to_numpy(),
    })

    # Localize unique item embeddings sequentially (10.4 GiB memmap -> ~100 MiB shard buffer)
    emb = vendor_data.open_embeddings(DATA_ROOT / 'train')
    try:
        ds.emb = emb
        ds._prep()
        both = np.concatenate([ds.cidx, ds.h_idx])
        ids = np.unique(both[both >= 0])
        del both
        compact = np.empty((len(ids), 128), dtype=np.int8)
        for s in range(0, len(ids), 65536):
            ix = ids[s : s + 65536]
            compact[s : s + len(ix)] = emb[ix]
        ds.emb = compact
        ds.cidx = np.where(ds.cidx >= 0, np.searchsorted(ids, ds.cidx), -1)
        ds.h_idx = np.where(ds.h_idx >= 0, np.searchsorted(ids, ds.h_idx), -1)
    finally:
        emb._mmap.close()
    return ds, time.monotonic() - t0


@torch.inference_mode()
def predict_ds(model, ds, mean, std, batch: int, device: torch.device, use_bf16: bool) -> tuple[np.ndarray, float]:
    t0 = time.monotonic()
    ids = np.argsort(ds.lens, kind='stable')
    pred = np.empty(int(ds.offset[-1]), dtype=np.float32)
    for n in range(0, len(ids), batch):
        ii = ids[n : n + batch]
        args = [v.to(device) for v in ds.batch(ii, mean, std)]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            scores = model(*args)
        scores_np = scores.float().cpu().numpy()
        for j, k in enumerate(ii):
            pred[ds.offset[k] : ds.offset[k + 1]] = scores_np[j, : ds.lens[k]]
        del args, scores, scores_np
    return pred, time.monotonic() - t0


def spearman_polars(a: np.ndarray, b: np.ndarray) -> float:
    df = pl.DataFrame({'a': a.astype(np.float64), 'b': b.astype(np.float64)})
    r = df.select(pl.corr(pl.col('a').rank('average'), pl.col('b').rank('average'))).item()
    return float(r)


def verify_shard0_bitwise(ctx: dict):
    """Compare fast train encoder against native tabpre_runtime.train_frame on positive feeds of shard 0."""
    raw_path = sorted((DATA_ROOT / 'train' / 'impressions').glob('part-*.parquet'))[0]
    raw_pos = pl.read_parquet(raw_path, columns=['feed_id', 'item_id', 'target']).filter(pl.col('target').list.sum() > 0)
    ds_ref = SimpleNamespace(raw=raw_pos, feats=ctx['features'])
    frame_ref = tabpre.train_frame(None, raw_path, ds_ref, ctx['manifest'])
    ref_mat = encode_tabpre_matrix(frame_ref, ctx['features'], ctx['mean'], ctx['std'], ctx['pre_live'])

    ds_fast, _ = prepare_train_shard(raw_path, ctx)
    fast_mat = ds_fast.tabpre_values
    ok = (len(raw_pos) == len(ds_fast.lens)) and np.array_equal(fast_mat, ref_mat)
    if not ok:
        max_d = float(np.max(np.abs(fast_mat - ref_mat))) if fast_mat.shape == ref_mat.shape else -1.0
        raise RuntimeError(f'Shard 0 bitwise train encoder mismatch: shapes {fast_mat.shape} vs {ref_mat.shape}, max_d={max_d}')
    del ds_fast
    gc.collect()
    log(f'BITWISE_TRAIN_ENCODER_OK shape={ref_mat.shape}')


def run_step_a(batch: int = 64):
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ctx = load_model_and_config(device)
    log(f'Model loaded strict=True: params={ctx["nparams"]} embeddings={len(ctx["embeddings"])} id_embeddings={len(ctx["id_emb"])}')
    for e in ctx['embeddings']:
        log(f'  emb {e["name"]}: ({e["num_embeddings"]}, {e["embedding_dim"]}), padding_idx={e["padding_idx"]}')
    if ctx['id_emb']:
        raise RuntimeError(f'Found item/user id embeddings: {ctx["id_emb"]}')

    verify_shard0_bitwise(ctx)

    # 1. Val parity vs epoch12_ema_val.parquet
    ref_val = pl.read_parquet(REF_VAL_PATH, columns=['feed_id', 'item_id', 'cand_idx', 'target', 'score', '_es']).sort('feed_id', 'cand_idx')
    lastval_mask = pl.read_parquet(LASTVAL_MASK_PATH).sort('feed_id')
    eval_feeds_set = set(lastval_mask.filter(pl.col('is_lastval') & ~pl.col('es_release'))['feed_id'].to_list())

    val_files = vendor_data.part_files(DATA_ROOT / 'val')
    val_parts_bf16 = []
    val_parts_fp32_s0 = None
    t_val = time.monotonic()
    for i, path in enumerate(val_files):
        ds = prepare_val_shard(path, ctx)
        try:
            pred_bf16, _ = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], batch, device, use_bf16=True)
            val_parts_bf16.append(ds.frame.with_columns(pl.Series('pred_bf16', pred_bf16)))
            if i == 0:
                pred_fp32, _ = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], 32, device, use_bf16=False)
                val_parts_fp32_s0 = ds.frame.with_columns(pl.Series('pred_fp32', pred_fp32))
        finally:
            ds.emb._mmap.close()
            del ds
    val_sec = time.monotonic() - t_val

    pred_val_df = pl.concat(val_parts_bf16).sort('feed_id', 'cand_idx')
    assert pred_val_df.select('feed_id', 'item_id', 'cand_idx').equals(ref_val.select('feed_id', 'item_id', 'cand_idx'))

    ref_scores = ref_val['score'].to_numpy()
    bf16_scores = pred_val_df['pred_bf16'].to_numpy()
    max_abs_bf16 = float(np.max(np.abs(bf16_scores - ref_scores)))
    mean_abs_bf16 = float(np.mean(np.abs(bf16_scores - ref_scores)))
    spearman_bf16 = spearman_polars(ref_scores, bf16_scores)

    # Check fp32 on shard 0
    s0_cmp = val_parts_fp32_s0.join(ref_val, on=['feed_id', 'item_id', 'cand_idx'], how='inner')
    fp32_s0_max_diff = float(np.max(np.abs(s0_cmp['pred_fp32'].to_numpy() - s0_cmp['score'].to_numpy())))
    fp32_s0_spearman = spearman_polars(s0_cmp['score'].to_numpy(), s0_cmp['pred_fp32'].to_numpy())

    _, nd_all = ndcg_per_feed(ref_val['feed_id'].to_numpy(), ref_val['target'].to_numpy(), bf16_scores)
    eval_df = ref_val.with_columns(pl.Series('pred_bf16', bf16_scores)).filter(pl.col('feed_id').is_in(eval_feeds_set))
    _, nd_eval = ndcg_per_feed(eval_df['feed_id'].to_numpy(), eval_df['target'].to_numpy(), eval_df['pred_bf16'].to_numpy())
    val_all_bf16 = float(nd_all.mean())
    val_eval_bf16 = float(nd_eval.mean())
    delta_eval = val_eval_bf16 - VAL_EVAL_REF

    log(f'VAL_PARITY bf16(batch={batch}): sec={val_sec:.1f}s max_abs_diff={max_abs_bf16:.6f} '
        f'mean_abs_diff={mean_abs_bf16:.6f} Spearman={spearman_bf16:.8f} '
        f'ALL={val_all_bf16:.6f} EVAL={val_eval_bf16:.6f} (delta={delta_eval:+.8f})')
    log(f'VAL_PARITY fp32(shard0): max_abs_diff={fp32_s0_max_diff:.8f} Spearman={fp32_s0_spearman:.10f}')

    # 2. 9 evenly spaced cached train shards
    train_files = sorted((DATA_ROOT / 'train' / 'impressions').glob('part-*.parquet'))
    diag_tmp = WORK_ROOT / 'tmp_diag9'
    diag_tmp.mkdir(parents=True, exist_ok=True)
    shard_stats = []
    diag_parts = []
    tot_cpu = tot_gpu = tot_wall = 0.0
    for idx in DIAG_SHARDS:
        t_s = time.monotonic()
        ds, cpu_s = prepare_train_shard(train_files[idx], ctx)
        pred, gpu_s = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], batch, device, use_bf16=True)
        fp32_note = None
        if idx == 0:
            pred32, gpu32_s = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], 32, device, use_bf16=False)
            fp32_note = dict(gpu_fp32_s=round(gpu32_s, 3), max_diff_bf16_vs_fp32=float(np.max(np.abs(pred - pred32))),
                             spearman_bf16_vs_fp32=spearman_polars(pred32, pred))
            del pred32
        fids = ds.frame['feed_id'].to_numpy()
        targs = ds.frame['target'].to_numpy()
        _, nd = ndcg_per_feed(fids, targs, pred)
        out_df = ds.frame.select('feed_id', 'item_id').with_columns(pl.Series('score', pred).cast(pl.Float32))
        part_file = diag_tmp / f'shard_{idx:05d}.parquet'
        out_df.write_parquet(part_file, compression='zstd', compression_level=6)
        diag_parts.append(part_file)
        wall_s = time.monotonic() - t_s
        tot_cpu += cpu_s
        tot_gpu += gpu_s
        tot_wall += wall_s

        # Constant-feed check (M >= 2)
        const_feeds = int(out_df.group_by('feed_id').agg(
            (pl.len() >= 2).alias('multi'),
            (pl.col('score').max() == pl.col('score').min()).alias('eq'),
        ).filter(pl.col('multi') & pl.col('eq')).height)
        zero_tgt = int((ds.raw['target'].list.sum() == 0).sum())
        st = dict(
            shard=idx,
            name=train_files[idx].name,
            feeds=int(len(ds.lens)),
            zero_target_feeds=zero_tgt,
            rows=int(len(out_df)),
            ndcg=float(nd.mean()),
            const_multi_feeds=const_feeds,
            nonfinite=int((~np.isfinite(pred)).sum()),
            cpu_s=round(cpu_s, 2),
            gpu_s=round(gpu_s, 2),
            wall_s=round(wall_s, 2),
            part_bytes=part_file.stat().st_size,
        )
        if fp32_note is not None:
            st['fp32_check'] = fp32_note
        shard_stats.append(st)
        log(f'TRAIN_DIAG shard={idx:3d} ndcg={st["ndcg"]:.6f} rows={st["rows"]} '
            f'cpu={st["cpu_s"]:.2f}s gpu={st["gpu_s"]:.2f}s wall={st["wall_s"]:.2f}s')
        del ds, pred, out_df
        gc.collect()

    # Combine 9 shards into one zstd level 6 parquet to measure overhead & projected full 512 size
    merged9 = WORK_ROOT / 'tmp_diag9_merged.parquet'
    pl.scan_parquet([str(p) for p in diag_parts]).select(
        pl.col('feed_id').cast(pl.Int32),
        pl.col('item_id').cast(pl.Int32),
        pl.col('score').cast(pl.Float32),
    ).sink_parquet(merged9, compression='zstd', compression_level=6)
    m9_schema = {k: str(v) for k, v in pl.read_parquet_schema(merged9).items()}
    m9_rows = int(pl.scan_parquet(merged9).select(pl.len()).collect().item())
    rows9 = sum(s['rows'] for s in shard_stats)
    assert m9_rows == rows9 and m9_schema == {'feed_id': 'Int32', 'item_id': 'Int32', 'score': 'Float32'}
    bytes9 = merged9.stat().st_size
    proj_bytes = int(bytes9 / rows9 * EXPECTED_TRAIN_ROWS)

    mean_train_ndcg = float(np.mean([s['ndcg'] for s in shard_stats]))
    weighted_train_ndcg = float(sum(s['ndcg'] * s['feeds'] for s in shard_stats) / sum(s['feeds'] for s in shard_stats))
    train_minus_val = mean_train_ndcg - VAL_ALL_REF

    pass_parity = (spearman_bf16 >= 0.9998) and (abs(delta_eval) <= 0.0001)
    pass_no_emb = len(ctx['id_emb']) == 0
    pass_gap_auto = train_minus_val <= 0.015
    hard_stop_gap = train_minus_val > 0.025

    report = dict(
        step='A',
        checkpoint=str(CKPT_PATH),
        model_params=ctx['nparams'],
        embeddings=ctx['embeddings'],
        id_embeddings_found=ctx['id_emb'],
        val_parity=dict(
            batch=batch,
            bf16_sec=round(val_sec, 2),
            max_abs_diff_bf16=max_abs_bf16,
            mean_abs_diff_bf16=mean_abs_bf16,
            spearman_bf16=spearman_bf16,
            all_ndcg_bf16=val_all_bf16,
            eval_ndcg_bf16=val_eval_bf16,
            eval_delta_vs_ref=delta_eval,
            fp32_shard0_max_abs_diff=fp32_s0_max_diff,
            fp32_shard0_spearman=fp32_s0_spearman,
        ),
        train_9shards=dict(
            shards=shard_stats,
            mean_ndcg=mean_train_ndcg,
            feed_weighted_mean_ndcg=weighted_train_ndcg,
            val_all_ref=VAL_ALL_REF,
            delta_vs_val_all=train_minus_val,
            avg_cpu_s=round(tot_cpu / 9, 2),
            avg_gpu_s=round(tot_gpu / 9, 2),
            avg_wall_s=round(tot_wall / 9, 2),
            est_512_sequential_min=round(tot_wall / 9 * 512 / 60, 1),
            est_512_pipelined_min=round(max(tot_cpu, tot_gpu) / 9 * 512 / 60, 1),
            merged9_rows=rows9,
            merged9_bytes=bytes9,
            bytes_per_row=round(bytes9 / rows9, 4),
            projected_512_bytes=proj_bytes,
            projected_under_1950MB=proj_bytes <= MAX_SINGLE_PARQUET_BYTES,
        ),
        gate=dict(
            pass_parity=pass_parity,
            pass_no_id_embeddings=pass_no_emb,
            pass_train_val_gap_auto=pass_gap_auto,
            hard_stop_gap=hard_stop_gap,
            auto_proceed_step_b=bool(pass_parity and pass_no_emb and pass_gap_auto),
            peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
        ),
    )
    out_json = WORK_ROOT / 'STEP_A_REPORT.json'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(f'STEP_A_DONE mean_train_ndcg={mean_train_ndcg:.6f} delta_vs_val={train_minus_val:+.6f} '
        f'proj_GB={proj_bytes / 1e9:.3f} auto_proceed={report["gate"]["auto_proceed_step_b"]}')
    return report


def run_step_b(batch: int = 64, use_bf16: bool = True):
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    parts_dir = WORK_ROOT / 'parts'
    parts_dir.mkdir(parents=True, exist_ok=True)
    receipts_path = WORK_ROOT / 'shards_metrics.jsonl'
    out_parquet = WORK_ROOT / 'g146_e12ema_train512.parquet'
    report_path = WORK_ROOT / 'REPORT.json'

    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = load_model_and_config(device)
    if ctx['id_emb']:
        raise RuntimeError(f'Refusing Step B: id embeddings present {ctx["id_emb"]}')

    v0_manifest = json.loads(V0_MANIFEST_PATH.read_bytes())['files']
    train_files = sorted((DATA_ROOT / 'train' / 'impressions').glob('part-*.parquet'))
    if len(train_files) != 512 or len(v0_manifest) != 512:
        raise RuntimeError(f'Expected 512 train shards, got {len(train_files)} / {len(v0_manifest)}')

    # Build map of already completed shards (resumable, verified)
    completed = {}
    if receipts_path.is_file():
        for line in receipts_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            p = parts_dir / rec['part_file']
            if p.is_file() and p.stat().st_size == rec['part_bytes']:
                completed[rec['shard']] = rec

    todo = [i for i in range(512) if i not in completed]
    log(f'STEP_B_START total=512 todo={len(todo)} already_done={len(completed)} bf16={use_bf16} batch={batch}')
    t_all = time.monotonic()

    if todo:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='train-prep') as pool:
            pending = (todo[0], pool.submit(prepare_train_shard, train_files[todo[0]], ctx))
            for pos_idx, shard_idx in enumerate(todo):
                cur_idx, future = pending
                assert cur_idx == shard_idx
                ds, cpu_s = future.result()
                if pos_idx + 1 < len(todo):
                    nxt = todo[pos_idx + 1]
                    pending = (nxt, pool.submit(prepare_train_shard, train_files[nxt], ctx))
                else:
                    pending = None

                expected_rows = int(v0_manifest[shard_idx]['rows'])
                if int(ds.offset[-1]) != expected_rows:
                    raise RuntimeError(f'Shard {shard_idx}: rows {int(ds.offset[-1])} != expected {expected_rows}')

                if torch.cuda.memory_reserved() > 19 * 1024**3:
                    torch.cuda.empty_cache()
                try:
                    pred, gpu_s = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], batch, device, use_bf16=use_bf16)
                    used_bs = batch
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    used_bs = max(32, batch // 2)
                    log(f'Shard {shard_idx}: CUDA OOM at batch={batch}, retrying with batch={used_bs}')
                    pred, gpu_s = predict_ds(ctx['model'], ds, ctx['mean'], ctx['std'], used_bs, device, use_bf16=use_bf16)
                nonfinite = int((~np.isfinite(pred)).sum())
                if nonfinite:
                    raise RuntimeError(f'Shard {shard_idx}: {nonfinite} nonfinite scores')

                out_df = ds.frame.select('feed_id', 'item_id').with_columns(pl.Series('score', pred).cast(pl.Float32))
                const_feeds = int(out_df.group_by('feed_id').agg(
                    (pl.len() >= 2).alias('multi'),
                    (pl.col('score').max() == pl.col('score').min()).alias('eq'),
                ).filter(pl.col('multi') & pl.col('eq')).height)
                if const_feeds:
                    raise RuntimeError(f'Shard {shard_idx}: {const_feeds} constant multi-item feeds')

                _, nd, nd10 = ndcg_both_per_feed(ds.frame['feed_id'].to_numpy(), ds.frame['target'].to_numpy(), pred)
                part_name = f'part-{shard_idx:05d}.parquet'
                part_path = parts_dir / part_name
                tmp_path = parts_dir / (part_name + '.tmp')
                out_df.write_parquet(tmp_path, compression='zstd', compression_level=6)
                tmp_path.replace(part_path)

                rec = dict(
                    shard=shard_idx,
                    source=train_files[shard_idx].name,
                    part_file=part_name,
                    part_bytes=part_path.stat().st_size,
                    rows=int(len(out_df)),
                    feeds=int(len(ds.lens)),
                    zero_target_feeds=int((ds.raw['target'].list.sum() == 0).sum()),
                    ndcg=float(nd.mean()),
                    ndcg10=float(nd10.mean()),
                    const_multi_feeds=const_feeds,
                    nonfinite=nonfinite,
                    batch_used=used_bs,
                    cpu_s=round(cpu_s, 2),
                    gpu_s=round(gpu_s, 2),
                )
                with receipts_path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(rec) + '\n')
                completed[shard_idx] = rec

                if shard_idx % 16 == 0 or shard_idx == 511 or pos_idx == len(todo) - 1:
                    avail_ram = psutil.virtual_memory().available / 2**30
                    log(f'STEP_B shard={shard_idx:3d}/511 done={len(completed)}/512 ndcg={rec["ndcg"]:.6f} '
                        f'ndcg10={rec["ndcg10"]:.6f} cpu={cpu_s:.2f}s gpu={gpu_s:.2f}s avail_ram={avail_ram:.2f}GiB')
                del ds, pred, out_df
                gc.collect()

    ordered_recs = [completed[i] for i in range(512)]
    part_paths = [str(parts_dir / r['part_file']) for r in ordered_recs]
    total_rows = sum(r['rows'] for r in ordered_recs)
    total_feeds = sum(r['feeds'] for r in ordered_recs)
    if total_rows != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(f'Total rows {total_rows} != expected {EXPECTED_TRAIN_ROWS}')

    log(f'MERGING 512 parts into {out_parquet} (zstd level 6)...')
    t_merge = time.monotonic()
    tmp_out = out_parquet.with_suffix('.parquet.tmp')
    pl.scan_parquet(part_paths).select(
        pl.col('feed_id').cast(pl.Int32),
        pl.col('item_id').cast(pl.Int32),
        pl.col('score').cast(pl.Float32),
    ).sink_parquet(tmp_out, compression='zstd', compression_level=6)
    tmp_out.replace(out_parquet)
    merge_s = time.monotonic() - t_merge

    out_bytes = out_parquet.stat().st_size
    out_sha = sha256_file(out_parquet)

    # Full scan integrity check on merged parquet (lazy streaming)
    actual_schema = {k: str(v) for k, v in pl.read_parquet_schema(out_parquet).items()}
    if actual_schema != {'feed_id': 'Int32', 'item_id': 'Int32', 'score': 'Float32'}:
        raise RuntimeError(f'Unexpected merged schema: {actual_schema}')
    verify_agg = pl.scan_parquet(out_parquet).select(
        pl.len().alias('rows'),
        pl.col('feed_id').n_unique().alias('feeds'),
        (pl.col('feed_id').is_null() | pl.col('item_id').is_null() | pl.col('score').is_null()).sum().alias('nulls'),
        (~pl.col('score').is_finite()).sum().alias('nonfinite'),
        pl.col('score').min().alias('min_score'),
        pl.col('score').max().alias('max_score'),
        pl.col('score').cast(pl.Float64).mean().alias('mean_score'),
        pl.col('score').cast(pl.Float64).std(ddof=0).alias('std_score'),
    ).collect()
    v_rows = int(verify_agg['rows'].item())
    v_feeds = int(verify_agg['feeds'].item())
    v_nulls = int(verify_agg['nulls'].item())
    v_nonfinite = int(verify_agg['nonfinite'].item())
    if v_rows != EXPECTED_TRAIN_ROWS or v_feeds != total_feeds or v_nulls != 0 or v_nonfinite != 0:
        raise RuntimeError(f'Merged integrity failed: rows={v_rows}, feeds={v_feeds}/{total_feeds}, nulls={v_nulls}, nonfinite={v_nonfinite}')

    def _ndcg_summary(key: str) -> dict:
        early = [r[key] for r in ordered_recs[:128]]
        mid = [r[key] for r in ordered_recs[128:384]]
        late = [r[key] for r in ordered_recs[384:]]
        all_v = [r[key] for r in ordered_recs]
        weighted = sum(r[key] * r['feeds'] for r in ordered_recs) / total_feeds
        return dict(
            mean_all_512=float(np.mean(all_v)),
            feed_weighted_mean_512=float(weighted),
            min_shard=float(np.min(all_v)),
            max_shard=float(np.max(all_v)),
            early_0_127=float(np.mean(early)),
            mid_128_383=float(np.mean(mid)),
            late_384_511=float(np.mean(late)),
            q0_102=float(np.mean([r[key] for r in ordered_recs[:103]])),
            q103_204=float(np.mean([r[key] for r in ordered_recs[103:205]])),
            q205_306=float(np.mean([r[key] for r in ordered_recs[205:307]])),
            q307_409=float(np.mean([r[key] for r in ordered_recs[307:410]])),
            q410_511=float(np.mean([r[key] for r in ordered_recs[410:]])),
        )

    ndcg_sum = _ndcg_summary('ndcg')
    ndcg10_sum = _ndcg_summary('ndcg10')

    report = dict(
        step='B',
        status='ok',
        checkpoint=str(CKPT_PATH),
        checkpoint_sha256=sha256_file(CKPT_PATH),
        precision='bf16' if use_bf16 else 'fp32',
        batch=batch,
        output_parquet=str(out_parquet),
        schema=actual_schema,
        rows=v_rows,
        feeds=v_feeds,
        nulls=v_nulls,
        nonfinite=v_nonfinite,
        constant_multi_item_feeds=sum(r['const_multi_feeds'] for r in ordered_recs),
        zero_target_feeds_total=sum(r.get('zero_target_feeds', 0) for r in ordered_recs),
        score_stats=dict(
            min=float(verify_agg['min_score'].item()),
            max=float(verify_agg['max_score'].item()),
            mean=float(verify_agg['mean_score'].item()),
            std=float(verify_agg['std_score'].item()),
        ),
        bytes=out_bytes,
        under_1950MB=out_bytes <= MAX_SINGLE_PARQUET_BYTES,
        sha256=out_sha,
        merge_seconds=round(merge_s, 1),
        total_seconds=round(time.monotonic() - t_all, 1),
        peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
        train_ndcg_summary=ndcg_sum,
        train_ndcg10_summary=ndcg10_sum,
    )
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(f'STEP_B_OK rows={v_rows} bytes={out_bytes} sha256={out_sha} '
        f'mean_ndcg={ndcg_sum["feed_weighted_mean_512"]:.6f} mean_ndcg10={ndcg10_sum["feed_weighted_mean_512"]:.6f}')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step-a', action='store_true')
    ap.add_argument('--step-b', action='store_true')
    ap.add_argument('--auto', action='store_true', help='Run Step A, then immediately Step B if gate passes.')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--fp32', action='store_true')
    args = ap.parse_args()

    if args.step_a or args.auto:
        rep_a = run_step_a(batch=args.batch)
        if args.auto:
            gate = rep_a['gate']
            if not gate['auto_proceed_step_b']:
                log(f'GATE_BLOCKED: {json.dumps(gate)}')
                raise SystemExit(2)
            log('GATE_PASSED: immediately starting Step B...')
            use_bf16 = (not args.fp32) and (rep_a['val_parity']['spearman_bf16'] >= 0.9999)
            run_step_b(batch=args.batch, use_bf16=use_bf16)
    elif args.step_b:
        run_step_b(batch=args.batch, use_bf16=not args.fp32)
    else:
        ap.error('Specify --step-a, --step-b, or --auto')


if __name__ == '__main__':
    main()
