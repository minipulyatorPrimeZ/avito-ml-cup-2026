"""Resume v2: explicit compatibility, transactional payloads, immutable exports."""
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path


def runtime(trainer):
    return sys.modules[trainer.__class__.__module__]


def mismatch(field, saved, current):
    raise RuntimeError(f'Resume mismatch {field}: saved={saved!r}; current={current!r}')


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from differences(a.get(k, '<missing>'), b.get(k, '<missing>'), f'{path}.{k}' if path else k)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b): yield path+'.length', len(a), len(b)
        for i,(u,v) in enumerate(zip(a,b)): yield from differences(u,v,f'{path}[{i}]')
    elif a != b:
        yield path, a, b


def digest(value):
    """Stable digest of tensor/optimizer/RNG trees, independent of torch.save ZIP."""
    import torch
    import numpy as np
    h = hashlib.sha256()
    def visit(v):
        h.update(type(v).__name__.encode() + b':')
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().contiguous()
            h.update(str((v.dtype, tuple(v.shape))).encode())
            h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=lambda k: (type(k).__name__, repr(k))): visit(k); visit(v[k])
        elif isinstance(v, (tuple, list)):
            for x in v: visit(x)
        else: h.update(repr(v).encode())
        h.update(b';')
    visit(value)
    return h.hexdigest()


PAYLOAD_FIELDS = ('model', 'optimizer', 'scaler', 'scheduler', 'position', 'state', 'rng',
                  'arithmetic', 'ema', 'ema_updates', 'epoch_orders')


def seal(payload):
    payload['format_version'] = 2
    payload['payload_sha256'] = {k: digest(payload[k]) for k in PAYLOAD_FIELDS}


def check_payload(t, s):
    if s.get('format_version') == 2 and set(s.get('payload_sha256', {})) != set(PAYLOAD_FIELDS):
        mismatch('payload_sha256.fields', sorted(PAYLOAD_FIELDS), sorted(s.get('payload_sha256', {})))
    for k, expected in s.get('payload_sha256', {}).items():
        actual = digest(s[k])
        if actual != expected: mismatch('payload.' + k + '.sha256', expected, actual)
    st = s['state']
    for k, v in s['position'].items():
        if st[k] != v: mismatch('position.' + k, v, st[k])
    for k in ('cycle', 'step'):
        if s['scheduler'][k] != st[k]: mismatch('scheduler.' + k, s['scheduler'][k], st[k])
    if s['scheduler']['cycles'] != t.r['cycles']: mismatch('scheduler.cycles', s['scheduler']['cycles'], t.r['cycles'])
    if s['scheduler']['steps_per_epoch'] != t.steps_per_epoch(): mismatch('scheduler.steps_per_epoch', s['scheduler']['steps_per_epoch'], t.steps_per_epoch())
    if s['arithmetic'] != t.arithmetic: mismatch('arithmetic', s['arithmetic'], t.arithmetic)
    if s['epoch_orders'] != t.epoch_orders: mismatch('epoch_orders', s['epoch_orders'], t.epoch_orders)
    if t.ema:
        orders = t.epoch_orders
        if not 0 <= st['epoch'] <= len(orders): mismatch('state.epoch.range', f'0..{len(orders)}', st['epoch'])
        counts = [(n+t.r['batch']-1)//t.r['batch'] for n in t.inputs['counts']]
        if not 0 <= st['file'] <= len(counts): mismatch('state.file.range', f'0..{len(counts)}', st['file'])
        order = orders[min(st['epoch'], len(orders)-1)]
        expected = st['epoch']*sum(counts)+sum(counts[i] for i in order[:st['file']])+st['batch']
        if st['global_step'] != expected: mismatch('state.global_step', expected, st['global_step'])
        if st['step'] != expected: mismatch('state.step', expected, st['step'])
        if s['ema_updates'] != max(0, expected-t.ema.warmup): mismatch('ema_updates', max(0, expected-t.ema.warmup), s['ema_updates'])
        steps = [int(x['step']) for x in s['optimizer']['state'].values() if 'step' in x]
        if expected and (not steps or max(steps) != expected or min(steps) < 1): mismatch('optimizer.step', expected, sorted(set(steps)))
    for k in ('batch_rng', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng'):
        if k not in s['rng']: mismatch('rng.'+k, 'required', '<missing>')


def source_hashes(root, sha):
    # Fixed execution inventory: output/CKPT JSON, clocks, docs and tests never enter it.
    compat = json.loads((root/'RESUME_COMPAT.json').read_text())
    names = set(compat['resume_v2_1']['source']) | {'kd_loss.py', 'model_postset.py'}
    return {name: sha(root/name) for name in sorted(names)}


def content_hashes(t):
    rt = runtime(t); inputs = t.inputs; result = {}
    for split, root in dict(train=inputs['emb_root'], **inputs.get('splits', {})).items():
        root = Path(root)
        files = inputs['files'] if split == 'train' else sorted((root/'impressions').glob('*.parquet'))
        for p in list(files) + [root/'item_embeddings/data.meta', root/'item_embeddings/data.memmap']:
            result[split+'/'+('item_embeddings/' if p.parent.name == 'item_embeddings' else 'impressions/')+p.name] = rt.sha(p)
    return result


def make_signature(t):
    rt = runtime(t)
    versions = dict(python=platform.python_version(), torch=str(rt.torch.__version__),
                    cuda=rt.torch.version.cuda, numpy=rt.np.__version__, polars=rt.pl.__version__)
    driver = None
    if t.device.type == 'cuda':
        import subprocess
        try:
            driver = subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=3,check=True).stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError): driver = 'unavailable'
    return dict(version=2, hard=dict(
        recipe={k:v for k,v in t.r.items() if k not in ('limit_hours', 'reserve_hours')},
        epoch_orders_sha256=digest(t.epoch_orders),
        data=t.inputs['data_fingerprint'], data_sha256=content_hashes(t),
        teacher=t.inputs.get('teacher_manifest_sha256'), normalization=t.inputs['norm'],
        manifest=t.inputs['manifest_sha256'], source_sha256=t.source_hashes(),
        version_major={k:v.split('.')[0] if v else None for k,v in versions.items()}, arithmetic=t.arithmetic),
        soft=dict(versions=versions, driver=driver, device=str(t.device),
            device_name=rt.torch.cuda.get_device_name(t.device) if t.device.type == 'cuda' else 'cpu',
            hostname=platform.node(), paths={k:str(t.inputs[k]) for k in ('emb_root', 'teacher_root') if k in t.inputs},
            mounts={k:v for k,v in sorted(os.environ.items()) if k.startswith('GPUHUB_DATA_')},
            out=str(t.out), ckpt=str(t.ckpt)))


def saved_shard_order(signature):
    if signature.get('version') != 2:
        return 'legacy'
    return signature['hard']['recipe'].get('shard_order', 'legacy')


def compatibility(t):
    return json.loads((runtime(t).ROOT/'RESUME_COMPAT.json').read_text())


def check_signature(t, saved):
    current = t.signature
    warnings = []
    stock_recipe = dict(shard_order='legacy', kd=vars(runtime(t).KDConfig()))
    if saved.get('version') == 2:
        hard = saved['hard']
        soft = saved['soft']
        if 'epoch_orders_sha256' not in hard and 'shard_order' not in hard['recipe'] and 'kd' not in hard['recipe']:
            previous = compatibility(t)['resume_v2_1']
            for field,a,b in differences(hard['source_sha256'], previous['source'], 'hard.source_sha256'):
                mismatch(field, a, b)
            hard = dict(hard, recipe=dict(hard['recipe'], **stock_recipe),
                        source_sha256=current['hard']['source_sha256'],
                        epoch_orders_sha256=current['hard']['epoch_orders_sha256'])
            warnings.append(dict(field='source_release', saved=previous['revision'], current='student-v3.1',
                                 note='Exact previous source pinned; checking legacy order and payload.'))
        elif 'model_postset.py' not in hard['source_sha256']:
            previous = compatibility(t)['student_v3']
            for field,a,b in differences(hard['source_sha256'], previous['source'], 'hard.source_sha256'):
                mismatch(field, a, b)
            hard = dict(hard, source_sha256=current['hard']['source_sha256'])
            warnings.append(dict(field='source_release', saved=previous['revision'], current='student-v3.1',
                                 note='Exact student-v3 source pinned; checking recipe and payload.'))
    else:
        # Exact historical execution-code groups, not an unrestricted ignore-source switch.
        compat = compatibility(t)
        source = saved['source_sha256']
        matched = next((r for r in compat['legacy'] if all(source.get(k) == v for k,v in r['source'].items())), None)
        if matched is None:
            best = min(compat['legacy'], key=lambda r: sum(source.get(k) != v for k,v in r['source'].items()))
            for k,v in best['source'].items():
                if source.get(k) != v: mismatch('source_sha256.'+k, source.get(k, '<missing>'), v)
            mismatch('source_sha256', source, 'known release required')
        hard = {k:saved.get(k) for k in ('recipe', 'data', 'teacher', 'normalization', 'manifest')}
        hard['recipe'] = copy.deepcopy(hard['recipe'])
        for k,v in (matched.get('recipe_defaults', {}) | stock_recipe).items():
            if k not in hard['recipe']: hard['recipe'][k] = v
        hard.update(source_sha256=current['hard']['source_sha256'], data_sha256=current['hard']['data_sha256'],
                    epoch_orders_sha256=current['hard']['epoch_orders_sha256'],
                    arithmetic=t.arithmetic, version_major=copy.deepcopy(current['hard']['version_major']))
        for k in ('torch', 'numpy', 'polars'):
            hard['version_major'][k] = saved[k].split('.')[0]
        soft = dict(versions={k:saved[k] for k in ('torch','numpy','polars')}, device=saved['device'])
        warnings.append(dict(field='legacy_format', saved=1, current=2, approved_source_release=matched['revision'],
            note='Legacy state has no byte-level raw-data/payload digest; checked original fields and structural invariants, pinning current bytes now.'))
    saved_mode = hard['recipe'].get('shard_order')
    current_mode = current['hard']['recipe']['shard_order']
    if saved_mode != current_mode:
        mismatch('hard.recipe.shard_order', saved_mode, current_mode)
    for field,a,b in differences(hard['recipe'], current['hard']['recipe'], 'hard.recipe'):
        mismatch(field, a, b)
    saved_fields = {k:v for k,v in hard.items() if k != 'recipe'}
    current_fields = {k:v for k,v in current['hard'].items() if k != 'recipe'}
    for field,a,b in differences(saved_fields, current_fields, 'hard'):
        mismatch(field, a, b)
    warnings.extend(dict(field=f,saved=a,current=b) for f,a,b in differences(soft, current['soft'], 'soft'))
    return warnings


def check_export_signature(t, field, saved):
    current = t.signature['hard']
    expected = digest(current)
    if saved == expected:
        return
    compat = compatibility(t)
    default_arch = (t.r.get('arch', 't3') == 't3' and not t.r.get('cat_rel', 0) and not t.r.get('dual_hm', 0))
    if default_arch:
        prev_v3 = copy.deepcopy(current)
        prev_v3['source_sha256'] = compat['student_v3']['source']
        if saved == digest(prev_v3):
            return
        # Pre-upgrade exports still carry the digest of the exact v2.1 hard signature.
        if t.r['shard_order'] == 'legacy' and t.kd == runtime(t).KDConfig():
            previous = {k:v for k,v in current.items() if k != 'epoch_orders_sha256'}
            previous['recipe'] = {k:v for k,v in current['recipe'].items() if k not in ('shard_order', 'kd')}
            previous['source_sha256'] = compat['resume_v2_1']['source']
            if saved == digest(previous):
                return
    mismatch(field, saved, expected)


def artifact_name(t, name):
    prefix = t.state.get('artifact_prefix', '')
    return name if not prefix or name.startswith(prefix) else prefix+name


def export_matches(t, path, epoch, ema):
    rt = runtime(t); value = rt.torch.load(path, map_location='cpu', weights_only=True)
    expected = t.ema.shadow if ema else t.model.state_dict()
    for field, want in [('epochs', epoch), ('a2_manifest_sha256', t.inputs['manifest_sha256']), ('a2_normalization', t.inputs['norm'])]:
        if value.get(field) != want: mismatch('export.'+str(path)+'.'+field, value.get(field), want)
    if value['nn_options']['nn_seed'] != t.r['seed']: mismatch('export.seed', value['nn_options']['nn_seed'], t.r['seed'])
    if 'resume_hard_sha256' in value:
        check_export_signature(t, 'export.'+str(path)+'.resume_hard_sha256', value['resume_hard_sha256'])
    if digest(value['state_dict']) != digest(expected): mismatch('export.'+str(path)+'.weights_sha256', digest(value['state_dict']), digest(expected))


def adopt_export(t, name, epoch, ema):
    rt = runtime(t); candidates = [p for p in (t.ckpt/name, t.out/name) if p.exists()]
    if not candidates: return False
    export_matches(t, candidates[0], epoch, ema)
    if len(candidates) == 2 and rt.sha(candidates[0]) != rt.sha(candidates[1]): mismatch('export.'+name+'.sha256', rt.sha(candidates[0]), rt.sha(candidates[1]))
    if not (t.ckpt/name).exists(): copy_atomic(t.out/name, t.ckpt/name)
    t.publish(name)
    if name not in t.state['exported']: t.state['exported'].append(name)
    t.state['inventory'][name] = dict(sha256=rt.sha(t.ckpt/name), bytes=(t.ckpt/name).stat().st_size)
    t.log('export_reused', path=name); t.save()
    return True


def copy_atomic(src, dest):
    import shutil
    dest = Path(dest)
    for attempt in range(6):
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name+'.tmp')
            with Path(src).open('rb') as fin, tmp.open('wb') as fout:
                shutil.copyfileobj(fin, fout)
                fout.flush(); os.fsync(fout.fileno())
            os.replace(tmp, dest)
            return
        except OSError:
            if attempt == 5: raise
            time.sleep(.2*2**attempt)


def publish(t, name):
    rt = runtime(t); src, dest = t.ckpt/name, t.out/name
    if dest.exists():
        if rt.sha(src) != rt.sha(dest): mismatch('published.'+name+'.sha256', rt.sha(dest), rt.sha(src))
        return
    copy_atomic(src, dest)


def recover_exports(t):
    """Accept a complete, self-consistent old final without touching its bytes or cursor.

    Partial exports ahead of the cursor get a separate namespace for replay.
    """
    rt = runtime(t)
    if not t.ema: return
    if t.state.get('completion_recovered'):
        for name, meta in t.state['completion_recovered']['artifacts'].items():
            base, relative = name.split('/', 1)
            path = (t.ckpt if base == 'ckpt' else t.out)/relative
            actual = rt.sha(path) if path.exists() else '<missing>'
            if actual != meta['sha256']: mismatch('recovered.'+name+'.sha256', meta['sha256'], actual)
    if t.state['done']: return
    epoch = t.r['cycles'][0]['epochs']
    variants = ('ema',) if 'teacher_root' in t.inputs else ('ema', 'regular')
    recovered = {}
    for variant in variants:
        names = [f'pretrain_ep{epoch}{"_ema" if variant == "ema" else ""}.pt', f'snapshots/epoch{epoch:02}_{variant}.pt']
        candidates = [base/name for name in names for base in (t.ckpt,t.out) if (base/name).exists()]
        meta_pairs = []
        for split in ('val', 'test'):
            name = f'pred/epoch{epoch:02}_{variant}_{split}.parquet'
            pairs = [(base/name, (base/name).with_suffix('.json')) for base in (t.ckpt,t.out)]
            valid = [(p,m) for p,m in pairs if p.exists() and m.exists()]
            if not valid: break
            p,m = valid[0]; meta = json.loads(m.read_text())
            if meta.get('sha256') != rt.sha(p): mismatch('final.'+str(p)+'.sha256', meta.get('sha256'), rt.sha(p))
            for field,want in [('epoch',epoch),('variant',variant),('split',split),('release_manifest_sha256',t.inputs['manifest_sha256'])]:
                if meta.get(field) != want: mismatch('final.'+str(m)+'.'+field, meta.get(field), want)
            for other,om in valid[1:]:
                if rt.sha(other) != rt.sha(p): mismatch('final.'+str(other)+'.sha256', rt.sha(p), rt.sha(other))
            meta_pairs.append((p,m,meta))
        if len(meta_pairs) != 2: continue
        hashes = {m['checkpoint_sha256'] for _,_,m in meta_pairs}
        if len(hashes) != 1: mismatch('final.'+variant+'.checkpoint_sha256', meta_pairs[0][2]['checkpoint_sha256'], meta_pairs[1][2]['checkpoint_sha256'])
        checkpoint = next((p for p in candidates if rt.sha(p) in hashes), None)
        if checkpoint is None: continue
        value = rt.torch.load(checkpoint,map_location='cpu',weights_only=True)
        for field,want in [('epochs',epoch),('a2_manifest_sha256',t.inputs['manifest_sha256']),('a2_normalization',t.inputs['norm']),('features',t.inputs['feats'])]:
            if value.get(field) != want: mismatch('final.'+str(checkpoint)+'.'+field, value.get(field), want)
        if 'resume_hard_sha256' in value:
            check_export_signature(t, 'final.'+str(checkpoint)+'.resume_hard_sha256', value['resume_hard_sha256'])
        options = value['nn_options']
        expected_options = dict(nn_seed=t.r['seed'], t3_no_f=t.r['no_f'], nn_d=128, nn_layers=4, nn_heads=4)
        if hasattr(rt,'transformer_options'):
            arch=rt.transformer_options(t.r);expected_options.update(nn_d=arch['width'],nn_layers=arch['layers'],nn_heads=arch['heads'])
        for field,want in expected_options.items():
            if options.get(field) != want: mismatch('final.nn_options.'+field,options.get(field),want)
        if options.get('arch', 't3') != t.r.get('arch', 't3'):
            mismatch('final.nn_options.arch', options.get('arch', 't3'), t.r.get('arch', 't3'))
        if bool(options.get('cat_rel', 0)) != bool(t.r.get('cat_rel', 0)):
            mismatch('final.nn_options.cat_rel', bool(options.get('cat_rel', 0)), bool(t.r.get('cat_rel', 0)))
        if bool(options.get('dual_hm', 0)) != bool(t.r.get('dual_hm', 0)):
            mismatch('final.nn_options.dual_hm', bool(options.get('dual_hm', 0)), bool(t.r.get('dual_hm', 0)))
        if 'teacher_root' in t.inputs and value['distillation']['teacher_manifest_sha256'] != t.inputs['teacher_manifest_sha256']:
            mismatch('final.teacher_manifest_sha256',value['distillation']['teacher_manifest_sha256'],t.inputs['teacher_manifest_sha256'])
        for p in [checkpoint]+[p for pair in meta_pairs for p in pair[:2]]:
            base = t.ckpt if p.is_relative_to(t.ckpt) else t.out
            name = ('ckpt/' if base == t.ckpt else 'out/')+p.relative_to(base).as_posix()
            recovered[name] = dict(sha256=rt.sha(p),bytes=p.stat().st_size)
    if len(recovered) == 5*len(variants):
        # Populate the ordinary output inventory too; downstream exporters read it.
        for scoped, meta in recovered.items():
            base, relative = scoped.split('/', 1)
            source = (t.ckpt if base == 'ckpt' else t.out)/relative
            for target in (t.ckpt/relative, t.out/relative):
                if not target.exists(): copy_atomic(source, target)
            # A conflicting old copy stays untouched and is never declared canonical.
            if all(rt.sha(root/relative) == meta['sha256'] for root in (t.ckpt,t.out)):
                if relative not in t.state['exported']: t.state['exported'].append(relative)
                t.state['inventory'][relative] = meta
        t.state['done'] = True
        t.state['completion_recovered'] = dict(note='Complete coherent final preserved; training cursor may lag. No replay or overwrite.',artifacts=recovered)
        t.log('final_recovered', **t.state['completion_recovered']); t.save()
        return
    # Never replay a stale cursor into a checkpoint from a later epoch.
    ahead = []
    for base in (t.ckpt,t.out):
        import re
        for p in list((base/'snapshots').glob('epoch*.pt'))+list(base.glob('pretrain_ep*.pt')):
            match = re.match(r'(?:epoch|pretrain_ep)([0-9]+)',p.name)
            if match and int(match[1]) > t.state['epoch']: ahead.append(str(p))
    if ahead and not t.state.get('artifact_prefix'):
        t.state['artifact_prefix'] = f'recovery_step{t.state["global_step"]}/'
        t.log('exports_ahead_of_state', preserved=ahead, new_namespace=t.state['artifact_prefix']); t.save()
