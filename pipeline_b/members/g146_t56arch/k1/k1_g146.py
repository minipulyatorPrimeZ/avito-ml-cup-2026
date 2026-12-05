"""K1s7 of g146 T56+v3 ARCH (--x01 --x02 --x03, seed 53, 512x12, EMA e12) on the frozen val folds.

Paths come from AVITO_DATA / AVITO_FEATS / AVITO_WORK (see ../README.md); all inputs are read-only.
Patches pkg4070_d29_ft native model.make_model with arch_g146.upgrade(..., ('x01', 'x02', 'x03')) and loads
epoch12_ema.pt with strict=True.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

DRY = '--dry-run' in sys.argv or '--plan' in sys.argv
if DRY:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

HERE = Path(__file__).resolve().parent
GLEB = HERE / 'k1_engine'
_FEATS = Path(os.environ.get('AVITO_FEATS', 'feats'))
DATA = Path(os.environ.get('AVITO_DATA', 'data'))
V1 = _FEATS / 'valtest_v1'
TABLE = _FEATS / 't56_stock' / 'table'
RELEASE = _FEATS / 'release'
ENCODING = HERE.parent / 'pre' / 'ENCODING'
A2NORM = _FEATS / 'a2norm126' / 'P0F_s42.pt'
PROBE = _FEATS / 'probe21'
INPUTS = Path(os.environ.get('AVITO_WORK', 'work')) / 'k1_g146_inputs'

ARMS = ('x01', 'x02', 'x03')
PRE_SEED, FT_SEED, EPOCHS = 53, 7, 12
Z_COLS = ['cand_tr', 'pos_tr', 'ctr_tr', 'mean_pos_tr', 'ctr_tr_rk', 'ctr_tr_z', 'ctr_tr_dmax']
VAL_ROWS, VAL_FEEDS, TEST_ROWS, TEST_FEEDS = 1_389_971, 14_423, 2_904_806, 28_595

sys.path.insert(0, str(HERE))
import arch_g146 as arch  # noqa: E402
ARCH_CFG = arch.load_cfg(HERE / 'ARCH.json')

sys.path.insert(0, str(GLEB))
from pkg4070_k1 import run as k1  # noqa: E402

np, pl, torch, nh, data = k1.np, k1.pl, k1.torch, k1.nh, k1.data
baseline = k1.baseline
assert k1.t3 is baseline.t3, 'expected shared native model module'
arch.patch_make_model(k1.t3, ARMS, ARCH_CFG)

_native_predict_fp32 = baseline.predict_fp32


def _safe_predict_fp32(network, ds, ids, mean, std, batch, device):
    b = min(batch, 32) if device.type == 'cuda' else batch
    baseline.release_memory(device)
    t0 = time.monotonic()
    try:
        return _native_predict_fp32(network, ds, ids, mean, std, b, device)
    finally:
        if device.type == 'cuda':
            avail_gib = k1.psutil.virtual_memory().available / k1.GIB
            vram_mib = round(torch.cuda.max_memory_reserved() / 2**20)
            baseline.release_memory(device)
            if len(ids) > 1000:
                log(f'predict_fp32 feeds={len(ids)} b={b} avail_ram={avail_gib:.2f}GiB peak_vram={vram_mib}MiB sec={time.monotonic()-t0:.1f}')


baseline.predict_fp32 = _safe_predict_fp32
k1.predict_fp32 = _safe_predict_fp32
sys.stdout.reconfigure(line_buffering=True)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def out_names(seed):
    tag = f'k1s{seed}'
    names = dict(val=f't56arch_x01x02x03_{tag}_lastval.parquet', test=f't56arch_x01x02x03_{tag}_test.parquet')
    if seed == 7:
        names.update(result='RESULT.json', sums='SHA256SUMS', zero_val='t56arch_x01x02x03_e12zero_lastval.parquet',
                     zero_test='t56arch_x01x02x03_e12zero_test.parquet')
    else:
        names.update(result=f'RESULT_{tag}.json', sums=f'SHA256SUMS_{tag}')
    return names


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%S'), message, flush=True)


def junction(link, target):
    if os.path.lexists(link):
        need(os.path.realpath(link) == os.path.realpath(target), f'{link} points elsewhere')
        return
    import _winapi
    _winapi.CreateJunction(str(target), str(link))


def setup_inputs():
    INPUTS.mkdir(parents=True, exist_ok=True)
    junction(INPUTS / 'cache', V1 / 'cache')
    junction(INPUTS / 'columns', TABLE)
    for name, digest in (('split_manifest_val_a2.parquet', baseline.FOLDS_SHA),
                         ('lastval_mask.parquet', baseline.LASTVAL_SHA)):
        dest = INPUTS / name
        if not dest.is_file() or sha(dest) != digest:
            need(sha(RELEASE / name) == digest, f'release {name} SHA differs')
            shutil.copyfile(RELEASE / name, dest)


def code_digests():
    files = [Path(__file__).resolve(), HERE / 'arch_g146.py', HERE / 'ARCH.json',
             GLEB / 'pkg4070_k1' / 'run.py', GLEB / 'pkg4070_d29_ft' / 'run.py',
             GLEB / 'pkg4070_d29_ft' / 'pack_inputs.py', GLEB / 'pkg4070_d29_ft' / 'k1s3.json',
             *sorted((GLEB / 'pkg4070_d29_ft' / 'native').rglob('*.py'))]
    return {str(p.relative_to(HERE)).replace('\\', '/'): sha(p) for p in files if '__pycache__' not in p.parts}


def load_checkpoint(path, ft_seed=FT_SEED):
    state = torch.load(path, map_location='cpu', weights_only=True)
    found_arms = arch.arms_from_state_dict(state['state_dict'])
    need(found_arms == ARMS, f'checkpoint g146 arms {found_arms} != expected {ARMS}')
    saved = {k: state[k] for k in ('features', 'files', 'epochs', 'nn_options', 'a2_arm', 'a2_manifest_sha256',
                                   'a2_normalization')}
    saved['ema'] = state['state_dict']
    saved['tab53n'] = True
    recipe = json.loads((GLEB / 'pkg4070_d29_ft' / 'k1s3.json').read_text(encoding='utf-8'))
    # G146S puts the requested PRE seed in .../seeds/pNN/ckpt/snapshots/epochNN_ema.pt.
    # Validate that seed against the checkpoint below; K1 keeps its own FT seed.
    root = Path(path).resolve().parents[2]
    pre_seed = PRE_SEED
    if root.parent == HERE.parent / 'seeds':
        need(root.name.startswith('p') and root.name[1:].isdigit(), f'bad G146S seed path: {root}')
        pre_seed = int(root.name[1:])
    recipe.update(nn_seed=pre_seed, nn_finetune_seed=ft_seed, nn_pretrain_epochs=saved['epochs'])
    options = dict(saved['nn_options'])
    need(not options.pop('t3_no_f', False), 'checkpoint disables the common features')
    need(saved['a2_arm'] == 'P0' and list(saved['files']) == list(range(512)) and len(saved['features']) == 104
         and options == nh.nn_options(recipe) and saved['a2_normalization']['features'] == saved['features'],
         f'checkpoint incompatible with the K1 recipe: {options} vs {nh.nn_options(recipe)}')
    need(saved['a2_manifest_sha256'] == baseline.FOLDS_SHA, 'checkpoint release fold manifest differs')
    per_idx = [i for i, f in enumerate(saved['features']) if f in k1.PERIOD]
    per_w = saved['ema']['g146_wide.weight'][:, per_idx + [len(saved['features']) + i for i in per_idx]]
    need(float(per_w.abs().max()) == 0.0, f'expected zero g146_wide period weights at init, got {float(per_w.abs().max())}')
    meta = dict(epochs=saved['epochs'], arms=list(found_arms), distillation=state.get('distillation'), keys=sorted(state))
    return saved, recipe, meta


def check_contract(saved, full):
    need(ENCODING.read_text().strip() == 'TAB53z', 'control encoding is not TAB53z')
    manifest = json.loads((TABLE / 'MANIFEST.json').read_text(encoding='utf-8'))
    features = saved['features']
    period = set(k1.PERIOD)
    need(manifest['features'] == features, 'table feature order differs from the checkpoint')
    need(len(period) == 30 and set(manifest['unavailable_pre']) == period, 'period columns differ (engine vs table)')
    need(set(manifest['train_live']) == set(features) - period, 'K1 live set differs from 104 - period')
    need(set(Z_COLS) <= set(features) - period, 'Z columns must be live')
    need(sha(TABLE / 'tabpre_norm.json') == manifest['norm_sha256'], 'table normalisation digest mismatch')
    fitted = json.loads((TABLE / 'tabpre_norm.json').read_text(encoding='utf-8'))
    base = torch.load(A2NORM, map_location='cpu', weights_only=True)['a2_normalization']
    mean = np.asarray(base['mean'], np.float32).copy()
    std = np.asarray(base['std'], np.float32).copy()
    for name, (center, scale) in fitted.items():
        mean[features.index(name)], std[features.index(name)] = center, scale
    keep = np.asarray([f not in period for f in features])
    norm = saved['a2_normalization']
    need(np.array_equal(np.asarray(norm['mean'], np.float32)[keep], mean[keep]) and
         np.array_equal(np.asarray(norm['std'], np.float32)[keep], std[keep]),
         'K1 checkpoint scale differs from the PRE table (install_ft override_norm)')
    checked = {}
    for split in ('val', 'test'):
        names = [p.name for p in data.part_files(DATA / split)]
        need(len(names) == 64 and set(names) == set(manifest[split]), f'table {split} inventory differs')
        for name in (names if full else names[:1]):
            need(sha(TABLE / split / name) == manifest[split][name]['sha256'], f'invalid T56 table {split}/{name}')
        checked[split] = len(names) if full else 1
    return dict(table_parts_sha_checked=checked, live=int(keep.sum()), period=len(period))


def check_stock(full):
    manifest = json.loads((V1 / 'n42_cache_manifest.json').read_text(encoding='utf-8'))
    count = 0
    for group, root in (('cache_files', V1), ('raw_files', DATA)):
        entries = manifest[group] if full else manifest[group][:1]
        for entry in entries:
            path = root / entry['path']
            need(path.stat().st_size == entry['size'] and sha(path) == entry['sha256'], f'{group}: {path} differs')
            count += 1
    for split, entry in manifest['embeddings'].items():
        folder = DATA / split / 'item_embeddings'
        need(sha(folder / 'data.meta') == entry['meta_sha256'] and (folder / 'data.memmap').stat().st_size == entry['size'],
             f'{split} embeddings differ')
    return count


def keyed(frame, split):
    cols = [pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)]
    if split == 'val':
        cols.append(pl.col('_es').cast(pl.Boolean))
    out = frame.select(cols).sort('feed_id', 'item_id')
    ref_cols = ['feed_id', 'item_id'] + (['_es'] if split == 'val' else [])
    ref = pl.read_parquet(PROBE / ('lastval.parquet' if split == 'val' else 'test.parquet'), columns=ref_cols)
    ref = ref.with_columns(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)).sort('feed_id', 'item_id')
    rows, feeds = (VAL_ROWS, VAL_FEEDS) if split == 'val' else (TEST_ROWS, TEST_FEEDS)
    need(out.height == ref.height == rows and out['feed_id'].n_unique() == feeds, f'{split}: row/feed count')
    need(out.select('feed_id', 'item_id').equals(ref.select('feed_id', 'item_id')), f'{split}: keys differ from probe21')
    need(not out.select('feed_id', 'item_id').is_duplicated().any(), f'{split}: duplicate keys')
    need(out['score'].is_finite().all(), f'{split}: nonfinite score')
    if split == 'val':
        need(out['_es'].equals(ref['_es']), 'val: _es flags differ from probe21')
    return out


def eval_ndcg(frame, folds):
    frame = frame.select('feed_id', 'item_id', 'score', 'target', '_es').with_columns(
        pl.col('feed_id').cast(folds.schema['feed_id']))
    scores, _ = baseline.score_eval(frame, folds)
    return float(scores.mean()), int(len(scores))


def write_out(frame, path):
    tmp = path.with_name(path.name + '.tmp')
    frame.write_parquet(tmp)
    tmp.replace(path)
    return sha(path)


def check_zero_receipt(path):
    receipt = path.with_suffix('.json')
    if receipt.is_file():
        need(json.loads(receipt.read_text(encoding='utf-8'))['sha256'] == sha(path), f'{path.name}: receipt SHA differs')


def check_z_columns(saved, ids):
    feats = saved['features']
    vz = k1.feed_dataset(INPUTS, DATA, 'val', saved, 'Z', smoke_ids=ids)
    vk = k1.feed_dataset(INPUTS, DATA, 'val', saved, 'K', smoke_ids=ids)
    changed = [f for i, f in enumerate(feats) if not np.array_equal(vz.x[:, i], vk.x[:, i], equal_nan=True)]
    need(set(changed) <= set(Z_COLS), f'Z changed non-impression columns: {changed}')
    first = data.part_files(DATA / 'val')[0].name
    table = (pl.read_parquet(TABLE / 'val' / first, columns=['feed_id', 'cand_idx', *Z_COLS])
             .filter(pl.col('feed_id').is_in(ids.implode())).sort('feed_id', 'cand_idx'))
    frame = vz.frame.select('feed_id', 'cand_idx')
    need(table.select('feed_id', 'cand_idx').cast(frame.schema).equals(frame), 'table keys differ from the Z frame')
    for col in Z_COLS:
        want = table[col].cast(pl.Float32).to_numpy()
        need(np.array_equal(vz.x[:, feats.index(col)], want, equal_nan=True), f'Z column {col} != table')
    missing = {c: int(np.isnan(vz.x[:, feats.index(c)]).sum()) for c in Z_COLS[:4]}
    return dict(rows=len(frame), changed_vs_stock=changed, missing_in_table=missing)


def dry_run(args):
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'dry run must hide CUDA')
    started = time.monotonic()
    setup_inputs()
    saved, recipe, meta = load_checkpoint(args.ckpt, args.ft_seed)
    contract = check_contract(saved, full=False)
    stock = check_stock(full=False)
    folds = baseline.release_inputs(INPUTS, DATA, saved, 200)
    smoke = k1.smoke(['K', 'Z'], INPUTS, DATA, dict(name=f't56arch_k1s{args.ft_seed}'), saved, recipe, folds, False)
    zcheck = check_z_columns(saved, folds['feed_id'])
    outputs = {}
    if args.zero_val and args.zero_test:
        dest = Path(args.work) / 'dry_out'
        dest.mkdir(parents=True, exist_ok=True)
        full_folds = baseline.release_inputs(INPUTS, DATA, saved, None)
        for split, src in (('val', Path(args.zero_val)), ('test', Path(args.zero_test))):
            check_zero_receipt(src)
            frame = pl.read_parquet(src)
            out = keyed(frame, split)
            outputs[split] = dict(rows=out.height, feeds=out['feed_id'].n_unique(),
                                  sha256=write_out(out, dest / f'zero_{split}.parquet'))
            if split == 'val':
                outputs[split]['LASTVAL_EVAL'], outputs[split]['eval_feeds'] = eval_ndcg(frame, full_folds)
    report = dict(mode='dry-run', checkpoint=str(args.ckpt), checkpoint_sha256=sha(args.ckpt), checkpoint_meta=meta,
                  recipe={k: recipe[k] for k in ('nn_finetune_seed', 'nn_seed', 'nn_finetune_lr', 'nn_epochs',
                                                 'nn_patience', 'nn_folds', 'nn_batch_size', 'nn_grad_clip')},
                  contract=contract, stock_files_checked=stock, smoke=smoke, z_columns=zcheck, output_stage=outputs,
                  cuda_initialized=torch.cuda.is_initialized(), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  torch=torch.__version__, seconds=round(time.monotonic() - started, 1), code=code_digests())
    write_json(Path(args.work) / 'DRY_RUN.json', report)
    log('DRY_RUN_OK ' + json.dumps(dict(smoke=smoke, z=zcheck, out=outputs), default=str))


def smoke_gpu(args):
    """1-fold, 1-step CUDA BF16 forward/backward + FP32 predict + zero NaN + strict=True + VAL parity."""
    started = time.monotonic()
    setup_inputs()
    saved, recipe, meta = load_checkpoint(args.ckpt, args.ft_seed)
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA/BF16 required')
    folds = baseline.release_inputs(INPUTS, DATA, saved, 200)
    fit, _, _ = k1.fold_indices(folds, 0)
    val = k1.feed_dataset(INPUTS, DATA, 'val', saved, 'Z', smoke_ids=folds['feed_id'])
    need(len(val.frame) > 0 and val.frame['feed_id'].n_unique() == len(folds), 'val smoke shape mismatch')
    arm_saved = k1.remap(saved, val.feats)
    mean, std = k1.normalize(val, fit, arm_saved, 'Z')
    device = torch.device('cuda')
    k1.runtime.AMP = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    net = k1.new_model(arm_saved, recipe, device, 0)
    nparams = sum(p.numel() for p in net.parameters())
    need(nparams == 2_648_265, f'expected 2,648,265 g146 params, got {nparams}')
    before = k1.predict_fp32(net, val, np.arange(len(val.lens)), mean, std, 128, device)
    need(np.isfinite(before).all() and len(before) == len(val.frame), 'nonfinite before logits or row mismatch')
    opt = torch.optim.Adam(net.parameters(), lr=recipe['nn_finetune_lr'])
    old_p = next(net.parameters()).detach().clone()
    k1.runtime.STEPS_LIMIT = 1
    try:
        loss = k1.runtime.train_epoch(net, val, fit, mean, std, 128, device, opt, grad_clip=recipe['nn_grad_clip'])
    finally:
        k1.runtime.STEPS_LIMIT = None
    need(np.isfinite(loss), f'nonfinite step loss: {loss}')
    need(not torch.equal(old_p, next(net.parameters())), 'parameter did not update after 1 Adam step')
    after = k1.predict_fp32(net, val, np.arange(len(val.lens)), mean, std, 128, device)
    need(np.isfinite(after).all() and not np.array_equal(before, after), 'nonfinite after logits or unchanged')
    res = dict(mode='smoke-gpu', params=nparams, arms=list(ARMS), smoke_feeds=len(val.lens), smoke_rows=len(val.frame),
               step_loss=loss, peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
               seconds=round(time.monotonic() - started, 1))
    write_json(Path(args.work) / 'SMOKE_GPU.json', res)
    log('SMOKE_GPU_OK ' + json.dumps(res))


def plan(args):
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'plan must hide CUDA')
    saved, recipe, meta = load_checkpoint(args.ckpt, args.ft_seed)
    names = out_names(args.ft_seed)
    report = dict(mode='plan', ft_seed=args.ft_seed, recipe_nn_finetune_seed=recipe['nn_finetune_seed'],
                  recipe_nn_seed=recipe['nn_seed'], torch_seed_fold0=recipe['nn_finetune_seed'] * 100,
                  checkpoint=str(args.ckpt), checkpoint_epochs=saved['epochs'], arms=list(ARMS),
                  work=str(args.work), outputs=names)
    log('PLAN_OK ' + json.dumps(report))


def run(args):
    import psutil
    psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
    started = time.monotonic()
    seed, names = args.ft_seed, out_names(args.ft_seed)
    work, out = Path(args.work), Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    setup_inputs()
    saved, recipe, meta = load_checkpoint(args.ckpt, seed)
    need(saved['epochs'] == EPOCHS, f'expected the EMA e{EPOCHS} snapshot, got e{saved["epochs"]}')
    contract = check_contract(saved, full=True)
    stock = check_stock(full=True)
    for src in (Path(args.zero_val), Path(args.zero_test)):
        check_zero_receipt(src)
    log(f'inputs verified: {contract} stock_files={stock}')
    folds = baseline.release_inputs(INPUTS, DATA, saved, None)
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA/BF16 required')
    signature = dict(checkpoint_sha256=sha(args.ckpt), arms=list(ARMS), code=code_digests(), ft_seed=seed)
    sig_path = work / 'RUN_INPUTS.json'
    if sig_path.is_file():
        need(json.loads(sig_path.read_text(encoding='utf-8')) == signature, 'run inputs or code changed; use a fresh --work')
    write_json(sig_path, signature)
    torch.cuda.init()
    baseline.guard_training_ram()
    k1.runtime.AMP = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    batch, arm_dir = 128, work / 'Z'
    if (work / 'BATCH128_OOM.json').exists():
        batch, arm_dir = 64, work / 'Z_b64x2'
    log(f'K1s{seed} g146_arch({",".join(ARMS)}): Adam {recipe["nn_finetune_lr"]} epochs {recipe["nn_epochs"]} batch {batch} -> {arm_dir}')
    torch.cuda.reset_peak_memory_stats()
    try:
        metrics, scenarios, groups = k1.run_arm('Z', INPUTS, DATA, arm_dir, folds, saved, recipe, device, batch, False,
                                                save_normalization=True)
    except torch.OutOfMemoryError as error:
        if batch != 128:
            raise
        write_json(work / 'BATCH128_OOM.json', dict(oom=str(error)))
        log('CUDA OOM at batch 128: repeating at 64 x 2')
        baseline.release_memory(device)
        batch, arm_dir = 64, work / 'Z_b64x2'
        metrics, scenarios, groups = k1.run_arm('Z', INPUTS, DATA, arm_dir, folds, saved, recipe, device, batch, False,
                                                save_normalization=True)
    need((arm_dir / 'normalization.pt').is_file(), f'{arm_dir / "normalization.pt"} was not written')
    log(f'K1 done: {metrics} LASTVAL_EVAL={float(scenarios["regular"].mean()):.6f}')
    files = {}
    val = pl.read_parquet(arm_dir / 'val_pred.parquet')
    k1_eval = eval_ndcg(val, folds)
    files[names['val']] = write_out(keyed(val, 'val'), out / names['val'])
    test = pl.read_parquet(arm_dir / 'test_pred.parquet')
    files[names['test']] = write_out(keyed(test, 'test'), out / names['test'])
    zval = pl.read_parquet(args.zero_val)
    zero_eval = eval_ndcg(zval, folds)
    if 'zero_val' in names:
        files[names['zero_val']] = write_out(keyed(zval, 'val'), out / names['zero_val'])
        files[names['zero_test']] = write_out(keyed(pl.read_parquet(args.zero_test), 'test'), out / names['zero_test'])
    result = dict(
        member=f'g146 T56+v3 ARCH x01x02x03 (RTX 3090): PRE seed {recipe["nn_seed"]}, teacher v3, 512x12, EMA e12; K1s{seed} x 5 release folds',
        engine='isolated k1_g146 + pkg4070_k1 + pkg4070_d29_ft + arch_g146(x01,x02,x03), TAB53z contract',
        checkpoint=str(args.ckpt), checkpoint_sha256=signature['checkpoint_sha256'], checkpoint_meta=meta,
        recipe={k: recipe[k] for k in ('nn_seed', 'nn_finetune_seed', 'nn_finetune_lr', 'nn_epochs', 'nn_patience',
                                       'nn_folds', 'nn_batch_size', 'nn_grad_clip', 'nn_pretrain_epochs')},
        batch=batch, amp_train='bf16', predict='fp32', LASTVAL_EVAL={f'k1s{seed}': k1_eval[0], 'e12_zero': zero_eval[0],
                                                                     'eval_feeds': k1_eval[1]},
        EVAL_previously_examined=True, k1_metrics=metrics, contract=contract, stock_files_checked=stock,
        zero_inputs={Path(args.zero_val).name: sha(args.zero_val), Path(args.zero_test).name: sha(args.zero_test)},
        folds={p.name: sha(p) for p in sorted((arm_dir / 'folds').glob('fold_*.pt'))},
        normalization=str(arm_dir / 'normalization.pt'), normalization_sha256=sha(arm_dir / 'normalization.pt'),
        versions=dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0), polars=pl.__version__, numpy=np.__version__),
        code=signature['code'], seconds=round(time.monotonic() - started, 1), outputs=files)
    write_json(out / names['result'], result)
    files[names['result']] = sha(out / names['result'])
    lines = ''.join(f'{digest}  {name}\n' for name, digest in sorted(files.items()))
    tmp = out / (names['sums'] + '.tmp')
    tmp.write_text(lines, encoding='ascii')
    tmp.replace(out / names['sums'])
    log('K1_OUT_OK ' + json.dumps(result['LASTVAL_EVAL']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--smoke-gpu', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--plan', action='store_true')
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--zero-val', type=Path)
    parser.add_argument('--zero-test', type=Path)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--ft-seed', type=int, default=FT_SEED)
    args = parser.parse_args()
    need(args.ft_seed > 0, '--ft-seed must be positive')
    if args.run:
        need(args.out and args.zero_val and args.zero_test, '--run needs --out, --zero-val, --zero-test')
        args.work.mkdir(parents=True, exist_ok=True)
        with baseline.run_lock(args.work.resolve()):
            run(args)
    elif args.smoke_gpu:
        args.work.mkdir(parents=True, exist_ok=True)
        with baseline.run_lock(args.work.resolve()):
            smoke_gpu(args)
    elif args.plan:
        plan(args)
    else:
        dry_run(args)


if __name__ == '__main__':
    main()
