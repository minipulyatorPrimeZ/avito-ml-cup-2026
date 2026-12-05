"""D student: exact loss/model/schedule, portable resumable CUDA execution."""
import os
# No MPS, no implicit CPU oversubscription. Production and tests use <=3 CPU threads.
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','POLARS_ASYNC_THREAD_COUNT','POLARS_MAX_BLOCKING_THREAD_COUNT'):
    os.environ[_key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse, contextlib, copy, gc, hashlib, json, math, mmap, platform, random, re, shutil, signal, statistics, sys, time
from dataclasses import asdict
sys.modules['pyarrow']=None  # Polars native IO; avoid optional Arrow background pools.
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'vendor'))
import numpy as np
import polars as pl
import psutil
import torch
from torch import nn
import resume_support as resume_v2
from src import data, nn_hist as nh
from model import T3Model
from distill_io import load_teacher,teacher_batch,soft_kl
from kd_loss import KDConfig, mixed_kd_loss
import activation_runtime
import model as native_model
activation_runtime.install(native_model)

def no_f_enabled():
    if os.environ.get("T3_NO_F", "0") != "0": raise ValueError("D requires the original numeric inputs, T3_NO_F=0")
    return False

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
RECIPE = json.loads((ROOT/'recipe.json').read_text(encoding='utf-8'))
GIB = 2**30
STOP = False
SHARD_ORDER = {
    'legacy': 'fixed per-epoch permutation, default_rng(23000+epoch), identical to D',
    'seed': 'per-epoch permutation, default_rng(seed*100003+epoch)',
}


def runtime_recipe(*, width=None, layers=None, heads=None, epochs=None, teacher=None,
                   teacher_dataset=None, teacher_manifest_sha256=None,
                   shard_order=None, kd=None, arch='t3', cat_rel=0, dual_hm=0):
    r = copy.deepcopy(RECIPE)
    r['mode'] = os.environ.get('T3_MODE', 'long16')
    r['no_f'] = no_f_enabled()
    if teacher is not None and not teacher:
        raise ValueError('Empty --teacher')
    if teacher is not None and teacher_dataset is not None and ('gleb-distill-teacher-' + teacher) != teacher_dataset:
        raise ValueError('Conflicting --teacher and --teacher-dataset')
    dataset = teacher_dataset if teacher_dataset is not None else (('gleb-distill-teacher-' + teacher) if teacher else os.environ.get('T3_TEACHER_DATASET', 'gleb-distill-teacher-v1'))
    if not isinstance(dataset, str) or not dataset.startswith('gleb-distill-teacher-') or len(dataset) <= len('gleb-distill-teacher-'):
        raise ValueError('Teacher dataset must start with gleb-distill-teacher-: ' + str(dataset))
    r['teacher_dataset'] = dataset
    releases = json.loads((ROOT/'TEACHER_RELEASES.json').read_text(encoding='utf-8'))
    entry = releases.get(dataset)
    pinned = entry.get('manifest_sha256') if isinstance(entry, dict) else None
    if teacher_manifest_sha256 is not None:
        if not isinstance(teacher_manifest_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', teacher_manifest_sha256):
            raise ValueError('Invalid --teacher-manifest-sha256: expected 64 lowercase hex characters')
        if pinned is not None and teacher_manifest_sha256 != pinned:
            raise ValueError('Teacher dataset has a different pinned manifest SHA: ' + dataset)
        r['teacher_manifest_sha256'] = teacher_manifest_sha256
    elif pinned is not None:
        r['teacher_manifest_sha256'] = pinned
    else:
        raise ValueError('Teacher dataset has no pinned release: ' + dataset)
    r['train_dataset'] = os.environ.get('T3_TRAIN_DATASET', 's26_full_train_20261115')
    if r['train_dataset']!='s26_full_train_20261115': raise ValueError('D fixes the s26_full_train_20261115 dataset')
    if r['mode'] != 'long16':
        raise ValueError('This package fixes T3_MODE=long16 (12 epoch cosine)')
    for key in ('limit_hours', 'reserve_hours'):
        r[key] = float(os.environ.get('T3_'+key.upper(), r[key]))
        if not math.isfinite(r[key]) or r[key] < 0 or (key == 'limit_hours' and r[key] == 0):
            raise ValueError(f'T3_{key.upper()}: требуется конечное положительное число (резерв может быть 0)')
    if r['mode'] == 'long16':
        r['cycles'] = [dict(epochs=r['long16']['epochs'], peak=5e-4, warmup=3000)]
        r['schedule'] = 'one warmup3000 + cosine to exact zero at epoch12; shadow EMA .9999 after warmup'
    r['shard_order'] = shard_order
    r['file_order'] = SHARD_ORDER[shard_order or 'seed']
    r['kd'] = asdict(kd or KDConfig())
    width = 128 if width is None else width
    layers = (6 if width == 192 else 4) if layers is None else layers
    heads = (6 if width == 192 else 4) if heads is None else heads
    if (width, layers, heads) not in ((128, 4, 4), (192, 6, 6)):
        raise ValueError('Supported transformer profiles: d128/l4/h4 or d192/l6/h6')
    if (width, layers, heads) != (128, 4, 4):
        r['transformer'] = dict(width=width, layers=layers, heads=heads, ffn=4*width)
    epochs = 12 if epochs is None else epochs
    if epochs not in (12, 24): raise ValueError('Epochs must be 12 or 24')
    if epochs != 12:
        warmup = r['long16']['warmup'] * epochs // 12
        r['long16'].update(epochs=epochs, warmup=warmup, ema_start='completed_steps>6000; first copy then average; never used in training')
        r['cycles'] = [dict(epochs=epochs, peak=5e-4, warmup=warmup)]
        r['snapshots'] = [8, 16, 24]
        r['schedule'] = 'one warmup6000 + cosine to exact zero at epoch24; shadow EMA .9999 after warmup'
    if arch not in ('t3', 'postset'):
        raise ValueError('Supported --arch values: t3, postset')
    if cat_rel not in (0, 1):
        raise ValueError('--cat-rel must be 0 or 1')
    if dual_hm not in (0, 1):
        raise ValueError('--dual-hm must be 0 or 1')
    cat_rel = int(cat_rel); dual_hm = int(dual_hm)
    if arch != 't3':
        r['arch'] = arch
    if cat_rel:
        r['cat_rel'] = 1
    if dual_hm:
        r['dual_hm'] = 1
    return r


def epoch_shard_orders(n_files, epochs, seed, mode):
    base = 23000 if mode == 'legacy' else seed * 100_003
    return [np.random.default_rng(base + ep).permutation(n_files).tolist()
            for ep in range(1, epochs + 1)]


def transformer_options(recipe):
    return recipe.get('transformer', dict(width=128, layers=4, heads=4, ffn=512))


def build_model(recipe, nf):
    t = transformer_options(recipe)
    arch = recipe.get('arch', 't3')
    cat_rel = bool(recipe.get('cat_rel', 0))
    dual_hm = bool(recipe.get('dual_hm', 0))
    if arch == 't3' and not cat_rel and not dual_hm:
        if t['width'] == 128:
            return T3Model(nf, True, balance=True)
        from model_ext import ExtendedT3
        return ExtendedT3(nf, True, dict(nn_d=t['width'], nn_layers=t['layers'], nn_heads=t['heads'], t3_balance_branches=True), 'T3L', False)
    from model_postset import PostSetT3Model
    return PostSetT3Model(nf, True, balance=True, d=t['width'], layers=t['layers'], heads=t['heads'],
                          dual_hm=dual_hm, cat_rel=cat_rel, postset=(arch == 'postset'))


class EMA:
    """LONG32 semantics: first post-warmup update copies weights, then averages."""
    def __init__(self, model, warmup, decay=.9999):
        self.shadow = {k:v.detach().clone() for k,v in model.state_dict().items()}
        self.updates = 0; self.warmup = warmup; self.decay = decay

    @torch.no_grad()
    def update(self, model, completed_steps):
        if completed_steps <= self.warmup: return
        for k,v in model.state_dict().items():
            if self.updates == 0 or not v.is_floating_point(): self.shadow[k].copy_(v)
            else: self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
        self.updates += 1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<20), b''): h.update(block)
    return h.hexdigest()


def _atomic_once(path, obj, binary=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb' if binary else 'w',**({} if binary else {'encoding':'utf-8'})) as f:
        if binary: torch.save(obj, f)
        else: json.dump(obj, f, ensure_ascii=False, indent=2); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def atomic(path,obj,binary=False):
    for attempt in range(6):
        try: return _atomic_once(path,obj,binary)
        except OSError:
            if attempt==5: raise
            time.sleep(.2*2**attempt)


def stop_handler(signum, frame):
    global STOP
    STOP = True


@contextlib.contextmanager
def checkpoint_lock(path):
    """OS-owned byte/flock lock: automatically released after an abrupt exit."""
    with Path(path).open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0, 2)
            if lock.tell() == 0: lock.write(b'0'); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as ex: raise RuntimeError('GPUHUB_CKPT уже занят') from ex
            try: yield
            finally:
                lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as ex: raise RuntimeError('GPUHUB_CKPT уже занят') from ex
            try: yield
            finally: fcntl.flock(lock, fcntl.LOCK_UN)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state(rng, device):
    return dict(batch_rng=copy.deepcopy(rng.bit_generator.state), python_rng=random.getstate(),
                numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                cuda_device_index=(device.index if device.index is not None else torch.cuda.current_device()) if device.type=='cuda' else None)


def restore_rng(s, rng, device):
    rng.bit_generator.state = s['batch_rng']; random.setstate(s['python_rng'])
    np.random.set_state(s['numpy_rng']); torch.set_rng_state(s['torch_rng'].cpu())
    if device.type=='cuda': torch.cuda.set_rng_state(s['cuda_rng'][s.get('cuda_device_index') or 0].cpu(),device=device)


def lr_at(step, total, warmup, peak):
    # step is zero-based. The LAST applied update reaches exactly zero.
    if step < warmup: return peak*(step+1)/warmup
    return peak*.5*(1+math.cos(math.pi*min(1.,(step-warmup)/max(1,total-1-warmup))))


def order_ids(ds, batch, rng):
    # Exactly t1_model/runtime.py pretraining order_ids (including partial chunk).
    order = rng.permutation(np.arange(len(ds.lens)))
    order = order[np.argsort(ds.lens[order],kind='stable')]
    chunks = [order[i:i+batch] for i in range(0,len(order),batch)]
    return np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])


def loss_fn(scores, args):
    # Exactly native T3 loss, with float32 loss arithmetic under BF16 autocast.
    scores=scores.float(); mask,y=args[3],args[4]; den=y.sum(1)
    rank=(-(y*torch.log_softmax(scores.masked_fill(~mask,-1e9),1)).sum(1)/den.clamp(min=1)).sum()/(den>0).sum().clamp(min=1)
    return rank+.3*nn.functional.binary_cross_entropy_with_logits(scores[mask],y[mask])


def scaler_for(arithmetic):
    return torch.amp.GradScaler('cuda',enabled=arithmetic=='fp16',init_scale=256.)


def train_batch(model, opt, scaler, args, arithmetic, lr, teacher, kd=KDConfig()):
    for group in opt.param_groups: group['lr']=lr
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if args[0].device.type=='cuda' else None
    for attempt in range(9):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args[0].device.type,dtype=torch.bfloat16 if arithmetic=='bf16' else torch.float16,enabled=arithmetic in ('bf16','fp16')):
            scores=model(*args[:11]); hard=loss_fn(scores,args)
            loss=mixed_kd_loss(hard,scores,teacher,args[3],kd)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss; checkpoint kept at last completed boundary')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
        if torch.isfinite(norm):
            scaler.step(opt); scaler.update()
            return float(loss.detach()), float(norm)
        if arithmetic!='fp16': raise RuntimeError(f'Nonfinite {arithmetic} gradient; checkpoint kept')
        # GradScaler skips the overflowing optimizer update and reduces its scale.
        # Retry the SAME dropout draw without advancing the schedule or position.
        scaler.step(opt); scaler.update()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None: torch.cuda.set_rng_state_all(cuda_rng)
    raise RuntimeError('fp16 gradients still overflow after 9 scale reductions; inspect checkpoint and log')


def mounted(name):
    for key in ('GPUHUB_DATA_'+name.upper(),'GPUHUB_DATA_'+name.upper().replace('-','_')):
        if os.environ.get(key):
            p=Path(os.environ[key]).resolve()
            if p.is_dir(): return p
            raise RuntimeError(f'{key}={p}: каталог отсутствует')
    raise RuntimeError(f'Не подключён набор {name}; требуется GPUHUB_DATA_{name.upper()}')


def locate(root, relative, split='train'):
    matches=[p for p in (root/relative,root/split/relative,root/'data'/relative,root/'data'/split/relative) if p.exists()]
    if len(matches)!=1: raise RuntimeError(f'{root}: ожидался ровно один {relative}; найдено {len(matches)}')
    return matches[0]


def load_train_file(path, emb_root, feats):
    # Stream one raw file. No v0/v1 conversion: P0 sets tabular x=None, as native.
    emb=data.open_embeddings(emb_root)
    try:
        ds=nh.TrainFile(path,{},feats,emb,local_emb=False); ds._prep()
        both=np.concatenate([ds.cidx,ds.h_idx]); ids=np.unique(both[both>=0]); del both
        compact=np.empty((len(ids),128),np.int8)
        for start in range(0,len(ids),65536):
            ix=ids[start:start+65536]
            if len(ix) and int(ix[-1])>=emb.shape[0]: raise RuntimeError('embedding_idx за пределами train embeddings')
            compact[start:start+len(ix)]=emb[ix]
            if hasattr(emb._mmap,'madvise'): emb._mmap.madvise(mmap.MADV_DONTNEED)
        ds.emb=compact
        ds.cidx=np.where(ds.cidx>=0,np.searchsorted(ids,ds.cidx),-1)
        ds.h_idx=np.where(ds.h_idx>=0,np.searchsorted(ids,ds.h_idx),-1)
    finally: emb._mmap.close()
    if len(ds.lens)==0: raise RuntimeError(f'{path}: нет target-positive лент')
    if psutil.Process().memory_info().rss>12*GIB: raise RuntimeError('RSS >12 GiB; остановка до расходования RAM слота')
    return ds


def available_ram():
    free=psutil.virtual_memory().available
    for root,limit_name,current_name in [('/sys/fs/cgroup','memory.max','memory.current'),('/sys/fs/cgroup/memory','memory.limit_in_bytes','memory.usage_in_bytes')]:
        try:
            limit=int((Path(root)/limit_name).read_text(encoding='utf-8')); current=int((Path(root)/current_name).read_text(encoding='utf-8'))
            stat={k:int(v) for k,v in (line.split() for line in (Path(root)/'memory.stat').read_text(encoding='utf-8').splitlines())}
            reclaim=stat.get('inactive_file',stat.get('total_inactive_file',0))
            free=min(free,max(0,limit-current+reclaim))
        except (OSError,ValueError): pass
    return free


def prepare_inputs(recipe=None):
    recipe=recipe or runtime_recipe()
    train=mounted(recipe['train_dataset'])
    impressions=locate(train,'impressions'); embdir=locate(train,'item_embeddings')
    if impressions.parent!=embdir.parent: raise RuntimeError('train/impressions и item_embeddings должны иметь общего родителя')
    files=sorted(impressions.glob('part-*.parquet'))
    if len(files)!=512: raise RuntimeError(f'Нужно ровно 512 файлов raw train, найдено {len(files)}')
    meta=json.loads((embdir/'data.meta').read_text(encoding='utf-8'))
    if meta['dtype']!='int8' or meta['shape'][1]!=128 or meta.get('order')!='C': raise RuntimeError(f'Неверный формат embeddings: {meta}')
    if (embdir/'data.memmap').stat().st_size!=math.prod(meta['shape']): raise RuntimeError('Размер embeddings не совпадает с data.meta')
    norm_file=mounted('a2norm126')/'P0F_s42.pt'
    if sha(norm_file)!=RECIPE['normalization_file_sha256']: raise RuntimeError('a2norm126 bytes differ from original D normalization source')
    norm=torch.load(norm_file,map_location='cpu',weights_only=True)['a2_normalization']
    if norm['features']!=RECIPE['features'] or norm['selected']!=list(range(512)): raise RuntimeError('a2norm126: features/selected не совпадают с T3 P0')
    manifest=mounted('a2split')/'split_manifest_val_a2.parquet'
    if sha(manifest)!=RECIPE['release_manifest_sha256']: raise RuntimeError('a2split: SHA релизной маски не совпал')
    man=pl.read_parquet(manifest).sort('feed_id')
    if man['feed_id'].n_unique()!=len(man) or man['es_release'].null_count(): raise RuntimeError('Неверная релизная ES/EVAL маска')
    # No local Polars hash is ever used as a split; the release mask is canonical.
    # Verify full raw val feed identities BEFORE training even though no VAL metric is computed.
    splits={}
    for split in ('val','test'):
        root=mounted(f's26_full_{split}_20261112')
        parts=locate(root,'impressions',split)
        embeddings=locate(root,'item_embeddings',split)
        if parts.parent!=embeddings.parent: raise RuntimeError(f'{split}: impressions/embeddings roots differ')
        splits[split]=embeddings.parent
    val=splits['val']/'impressions'
    val_ids=pl.concat([pl.read_parquet(p,columns=['feed_id','user_id']) for p in sorted(val.glob('part-*.parquet'))]).sort('feed_id')
    if not val_ids.equals(man.select('feed_id','user_id')): raise RuntimeError('s26 val feed/user IDs отличаются от релиза a2split')
    canonical=val_ids.join(man.select('feed_id','es_release'),on='feed_id',how='left',validate='1:1').sort('feed_id')
    if not canonical['es_release'].equals(man['es_release']): raise RuntimeError('Локальная canonical ES/EVAL маска отличается от релиза')
    required={'feed_id','item_id','item_id__embedding_idx','category_id','target','user_embedding','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source',*[f'f{i}' for i in range(1,6)]}
    counts=[]; descriptors=[]
    for p in files:
        schema=pl.read_parquet_schema(p)
        if not required.issubset(schema): raise RuntimeError(f'{p.name}: не raw nested train; отсутствует {sorted(required-set(schema))}')
        if schema['target'].base_type()!=pl.List: raise RuntimeError(f'{p.name}: target должен быть list')
        n=int((pl.read_parquet(p,columns=['target'])['target'].list.sum()>0).sum())
        if n==0: raise RuntimeError(f'{p.name}: нет positive feeds')
        counts.append(n); descriptors.append(dict(name=p.name,size=p.stat().st_size,positive_feeds=n))
    # No full multi-GB SHA scan during preflight; hub archive transport and dataset choice are external.
    fingerprint=hashlib.sha256(json.dumps(descriptors,sort_keys=True).encode()).hexdigest()
    teacher_root=mounted(recipe['teacher_dataset'])
    from distill_io import verify_manifest
    teacher_manifest_sha256=verify_manifest(teacher_root,files,dataset=recipe['teacher_dataset'])
    if teacher_manifest_sha256!=recipe['teacher_manifest_sha256']: raise RuntimeError('Teacher manifest is not the pinned D release')
    expected=json.loads((ROOT/'step_counts.json').read_text())['counts']
    if counts!=expected or 12*sum((n+127)//128 for n in counts)!=299016: raise RuntimeError('Full-train feed counts differ from D')
    return dict(teacher_root=teacher_root,teacher_manifest_sha256=teacher_manifest_sha256,files=files,emb_root=embdir.parent,norm=norm,feats=norm['features'],counts=counts,splits=splits,manifest=man,
                data_fingerprint=fingerprint,release_mask_equal=True,manifest_sha256=sha(manifest),format='raw nested train + int8 embeddings; native P0 x=None')


class Trainer:
    def __init__(self, inputs, out, ckpt, recipe=None, device='cuda', arithmetic='fp32', choice=None):
        self.inputs=inputs; self.r=copy.deepcopy(recipe or runtime_recipe()); self.out=Path(out); self.ckpt=Path(ckpt)
        self.out.mkdir(parents=True,exist_ok=True); self.ckpt.mkdir(parents=True,exist_ok=True)
        self.progress=self.ckpt/'latest.pt'; self.device=torch.device(device)
        saved = torch.load(self.progress, map_location='cpu', weights_only=False) if self.progress.exists() else None
        mode = self.r.get('shard_order')
        if mode is None:
            mode = resume_v2.saved_shard_order(saved['signature']) if saved is not None else 'seed'
        if mode not in SHARD_ORDER:
            raise ValueError(f'Invalid shard order: {mode!r}')
        self.r.update(shard_order=mode, file_order=SHARD_ORDER[mode])
        self.kd = KDConfig(**self.r.get('kd', {}))
        self.r['kd'] = asdict(self.kd)
        self.started=time.monotonic(); self.base_elapsed=0.; self.session_elapsed=0.
        self.rng=np.random.default_rng(self.r['seed']); seed_all(self.r['seed'])
        self.model=build_model(self.r,len(inputs['feats'])).to(self.device).train()

        self.ema=EMA(self.model,self.r['cycles'][0]['warmup']) if self.r['mode']=='long16' else None
        self.epoch_orders = (epoch_shard_orders(len(inputs['files']), self.r['cycles'][0]['epochs'],
                                               self.r['seed'], mode) if self.ema else None)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=.0005,weight_decay=.01)
        self.arithmetic=arithmetic; self.scaler=scaler_for(arithmetic); self.choice=choice or {}
        self.state=dict(cycle=0,epoch=0,file=0,batch=0,step=0,global_step=0,cycle3=None,done=False,
                        order=None,file_elapsed=0.,file_losses=[],epoch_losses=[],window_losses=[],times=[],all_losses=[],log=[],exported=[],pending_snapshot=None,inventory={})
        # Limits are operational controls; changing them must not invalidate resumable training.
        self.signature=resume_v2.make_signature(self)
        if saved is not None: self.resume(saved)

    @staticmethod
    def source_hashes():
        return resume_v2.source_hashes(ROOT,sha)

    def elapsed(self): return self.base_elapsed+time.monotonic()-self.started

    def log(self,event,**kw):
        row=dict(event=event,global_step=self.state['global_step'],cycle=self.state['cycle']+1,epoch=self.state['epoch']+1,**kw)
        self.state['log'].append(row)
        with (self.out/'train_log.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
        print(json.dumps(row,ensure_ascii=False),flush=True)

    def save(self):
        payload=dict(format_version=1,signature=self.signature,model=self.model.state_dict(),optimizer=self.opt.state_dict(),
            scaler=self.scaler.state_dict(),scheduler=dict(cycle=self.state['cycle'],step=self.state['step'],steps_per_epoch=self.steps_per_epoch(),cycles=self.r['cycles']),
            position={k:self.state[k] for k in ('cycle','epoch','file','batch')},state=self.state,rng=rng_state(self.rng,self.device),
            arithmetic=self.arithmetic,arithmetic_choice=self.choice,elapsed_seconds=self.elapsed(),
            ema=self.ema.shadow if self.ema else None,ema_updates=self.ema.updates if self.ema else 0,epoch_orders=self.epoch_orders)
        resume_v2.seal(payload)
        atomic(self.progress,payload,binary=True)
        atomic(self.ckpt/'progress.json',dict(**payload['position'],global_step=self.state['global_step'],elapsed_seconds=self.elapsed(),arithmetic=self.arithmetic,done=self.state['done']))

    def resume(self,s):
        warnings=resume_v2.check_signature(self,s['signature'])
        resume_v2.check_payload(self,s)
        self.model.load_state_dict(s['model'],strict=True); self.opt.load_state_dict(s['optimizer'])
        self.arithmetic=s['arithmetic']; self.choice=s['arithmetic_choice']; self.scaler=scaler_for(self.arithmetic); self.scaler.load_state_dict(s['scaler'])
        self.state=s['state']; self.base_elapsed=s['elapsed_seconds']; self.started=time.monotonic()
        if self.ema:
            for k,v in s['ema'].items(): self.ema.shadow[k].copy_(v)
            self.ema.updates=s['ema_updates']
            if s['epoch_orders']!=self.epoch_orders: raise RuntimeError('Resume epoch file orders changed')
            self.epoch_orders=s['epoch_orders']
        restore_rng(s['rng'],self.rng,self.device)
        for name in self.state['exported']:
            src=self.ckpt/name; dest=self.out/name
            if not src.exists() and dest.exists(): resume_v2.copy_atomic(dest,src)
            if not src.exists(): raise RuntimeError(f'Отсутствует сохранённый результат {src}')
            expected=self.state['inventory'][name]['sha256']
            if sha(src)!=expected: resume_v2.mismatch('inventory.'+name+'.sha256',expected,sha(src))
            self.publish(name)
        # Rebuild the append-only view from transactional checkpoint: no duplicates after a crash.
        with (self.out/'train_log.jsonl').open('w',encoding='utf-8') as f:
            for row in self.state['log']: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        for warning in warnings: self.log('resume_warning',**warning)
        resume_v2.recover_exports(self)
        print('RESUMED',s['position'],'step',self.state['global_step'],'arithmetic',self.arithmetic,flush=True)

    def steps_per_epoch(self): return sum((n+self.r['batch']-1)//self.r['batch'] for n in self.inputs['counts'])

    def publish(self,name):
        resume_v2.publish(self,name)

    def artifact_name(self,name):
        return resume_v2.artifact_name(self,name)

    def export(self,epochs,ema=False,name=None):
        name=name or f'pretrain_ep{epochs}{"_ema" if ema else ""}.pt'
        name=self.artifact_name(name)
        if resume_v2.adopt_export(self,name,epochs,ema): return
        weights=self.ema.shadow if ema else self.model.state_dict()
        options=dict(nn_seed=self.r['seed'],nn_pos_tower=False,nn_recency=False,nn_set_layer=False,nn_score='mha',nn_d=128,nn_layers=4,nn_heads=4,nn_hist_len=256,nn_cand_attn=False,nn_residual=False,nn_match_heads=8,nn_match_rank=16,nn_feed_rel=True)
        t=transformer_options(self.r)
        options.update(nn_d=t['width'],nn_layers=t['layers'],nn_heads=t['heads'])
        options['t3_no_f']=self.r['no_f']
        if self.r.get('arch', 't3') != 't3':
            options['arch'] = self.r['arch']
        if self.r.get('cat_rel', 0):
            options['cat_rel'] = True
        if self.r.get('dual_hm', 0):
            options['dual_hm'] = True
        atomic(self.ckpt/name,dict(state_dict={k:v.detach().cpu() for k,v in weights.items()},features=self.inputs['feats'],
            files=list(range(len(self.inputs['files']))),file_seconds=self.state['times'],epochs=epochs,nn_options=options,
            a2_arm='P0',a2_manifest_sha256=self.inputs['manifest_sha256'],a2_normalization=self.inputs['norm'],
            resume_hard_sha256=resume_v2.digest(self.signature['hard']),
            distillation=dict(recipe='D',tau=self.kd.tau,hard_weight=1.-self.kd.alpha,soft_weight=self.kd.alpha,
                tau_squared=self.kd.tau**2,raw_student=not self.kd.student_znorm,kd_mode=self.kd.mode,kd_topk=self.kd.topk,
                teacher_manifest_sha256=self.inputs.get('teacher_manifest_sha256'),P0_x_None=True)),binary=True)
        self.publish(name)
        if name not in self.state['exported']: self.state['exported'].append(name)
        self.state['inventory'][name]=dict(sha256=sha(self.out/name),bytes=(self.out/name).stat().st_size)
        self.log('export',path=name,sha256=self.state['inventory'][name]['sha256'])
        self.save()

    def snapshot(self,epoch):
        from snapshot import predict
        saved_rng=rng_state(self.rng,self.device)
        try:
            for variant in ('ema',):
                name=self.artifact_name(f'snapshots/epoch{epoch:02}_{variant}.pt')
                if name not in self.state['exported']:
                    self.export(epoch,ema=variant=='ema',name=name); self.save()
                for split in ('val','test'):
                    dest=self.artifact_name(f'pred/epoch{epoch:02}_{variant}_{split}.parquet')
                    if dest in self.state['exported']: continue
                    predict(self,self.ckpt/name,variant,split,self.ckpt/dest,epoch)
                    restore_rng(saved_rng,self.rng,self.device)
                    for path in (dest,Path(dest).with_suffix('.json').as_posix()):
                        self.publish(path); self.state['exported'].append(path)
                        self.state['inventory'][path]=dict(sha256=sha(self.out/path),bytes=(self.out/path).stat().st_size)
                    self.log('zero_shot',path=dest,sha256=self.state['inventory'][dest]['sha256']); self.save()
        finally:
            restore_rng(saved_rng,self.rng,self.device)
        self.state['pending_snapshot']=None; self.save()

    def manifest(self,status):
        outputs=copy.deepcopy(self.state['inventory'])
        if (self.out/'train_log.jsonl').exists():
            p=self.out/'train_log.jsonl';outputs[p.name]=dict(sha256=sha(p),bytes=p.stat().st_size)
        atomic(self.out/'manifest.json',dict(status=status,seed=self.r['seed'],mode=self.r['mode'],recipe=self.r,arithmetic=self.arithmetic,arithmetic_choice=self.choice,
            limit_hours=self.r['limit_hours'],reserve_hours=self.r['reserve_hours'],resumable=status!='complete',
            completion_recovered=self.state.get('completion_recovered'),artifact_prefix=self.state.get('artifact_prefix'),
            ema_updates=self.ema.updates if self.ema else 0,epoch_orders=self.epoch_orders,
            versions=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,polars=pl.__version__,psutil=psutil.__version__),
            gpu=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else 'cpu',source_sha256=self.source_hashes(),
            data_fingerprint=self.inputs['data_fingerprint'],release_manifest_sha256=self.inputs['manifest_sha256'],release_mask_equal=self.inputs.get('release_mask_equal'),
            elapsed_seconds=self.elapsed(),position={k:self.state[k] for k in ('cycle','epoch','file','batch')},cycle3=self.state['cycle3'],outputs=outputs,
            checkpoint=dict(path=str(self.progress),bytes=self.progress.stat().st_size if self.progress.exists() else 0,sha256=sha(self.progress) if self.progress.exists() else None),
            manifest_self_sha256='Внешний SHA после завершения; рекурсивный self-hash не включён'))

    def run(self,loader=load_train_file,stop_after_batches=None,stop_after_files=None):
        st=self.state; executed=completed=0
        while not st['done']:
            if STOP: self.save(); self.manifest('paused'); return 75
            if self.elapsed()>=(self.r['limit_hours']-self.r['reserve_hours'])*3600: return self.budget_stop()
            if st['pending_snapshot'] is not None:
                from snapshot import PredictionPause
                try: self.snapshot(st['pending_snapshot'])
                except PredictionPause as ex:
                    if ex.code==76: return self.budget_stop()
                    self.save(); self.manifest('paused'); return 75
            ci=st['cycle']; cycle=self.r['cycles'][ci]
            if st['epoch']>=cycle['epochs']:
                if self.ema:
                    for ema in (True,):
                        assert self.artifact_name(f'snapshots/epoch{cycle["epochs"]:02}_ema.pt') in st['exported']
                    st['done']=True
                elif ci==0:
                    recent=st['times'][-len(self.inputs['files']):]
                    per=max(statistics.mean(recent),statistics.median(recent))
                    required=per*len(self.inputs['files'])*self.r['cycles'][1]['epochs']*1.15
                    remaining=self.r['limit_hours']*3600-self.elapsed()
                    fits=remaining>=required+self.r['reserve_hours']*3600
                    self.log('cycle2_forecast',fits=fits,estimated_seconds=required,remaining_seconds=remaining,
                             reserve_seconds=self.r['reserve_hours']*3600,will_start=True)
                    print('цикл 2 помещается в лимит с резервом' if fits else 'цикл 2 не поместится в лимит, потребуется продолжение',flush=True)
                if ci==1:
                    if f'pretrain_ep8.pt' not in st['exported']: self.export(8)
                    if st['cycle3'] is None:
                        recent=st['times'][-len(self.inputs['files']):]
                        per=max(statistics.mean(recent),statistics.median(recent))
                        required=per*len(self.inputs['files'])*self.r['cycles'][2]['epochs']*1.15
                        remaining=self.r['limit_hours']*3600-self.elapsed()
                        st['cycle3']=dict(run=remaining>=required+self.r['reserve_hours']*3600,seconds_per_file=per,estimated_seconds=required,remaining_seconds=remaining,reserve_seconds=self.r['reserve_hours']*3600)
                        self.log('cycle3_decision',**st['cycle3'])
                    if not st['cycle3']['run']: st['done']=True
                if ci==2:
                    self.export(12); st['done']=True
                if st['done']:
                    self.save(); self.manifest('complete'); return 0
                st.update(cycle=ci+1,epoch=0,file=0,batch=0,step=0,order=None)
                self.log('cycle_start',optimizer_moments_retained=True,optimizer_steps=sorted(set(float(v['step']) for v in self.opt.state.values())))
                self.save(); continue
            if self.elapsed()>=(self.r['limit_hours']-self.r['reserve_hours'])*3600:
                return self.budget_stop()
            fi=st['file']; source=self.epoch_orders[st['epoch']][fi] if self.ema else fi
            path=self.inputs['files'][source]; started=time.monotonic(); last_save=started
            ds=loader(path,self.inputs['emb_root'],self.inputs['feats'])
            if len(ds.lens)!=self.inputs['counts'][source]: raise RuntimeError(f'{path}: positive feed count changed')
            if st['order'] is None: st['order']=order_ids(ds,self.r['batch'],self.rng)
            teacher=load_teacher(self.inputs['teacher_root'],path,ds)
            ids=st['order']; num_batches=(len(ids)+self.r['batch']-1)//self.r['batch']; self.model.train()
            total=cycle['epochs']*self.steps_per_epoch()
            # A periodic checkpoint may contain the last batch of a file already applied.
            lr=self.opt.param_groups[0]['lr']
            for bi in range(st['batch'],num_batches):
                if STOP:
                    st['file_elapsed']+=time.monotonic()-started
                    self.save(); self.manifest('paused'); return 75
                if self.elapsed()>=(self.r['limit_hours']-self.r['reserve_hours'])*3600:
                    st['file_elapsed']+=time.monotonic()-started
                    return self.budget_stop()
                args=[v.to(self.device) for v in ds.batch(ids[bi*self.r['batch']:(bi+1)*self.r['batch']],self.inputs['norm']['mean'],self.inputs['norm']['std'])]
                lr=lr_at(st['step'],total,cycle['warmup'],cycle['peak'])
                q=teacher_batch(teacher,ds,ids[bi*self.r['batch']:(bi+1)*self.r['batch']],args[3],self.device)
                loss,norm=train_batch(self.model,self.opt,self.scaler,args,self.arithmetic,lr,q,self.kd)
                if psutil.Process().memory_info().rss>12*GIB: raise RuntimeError('RSS >12 GiB during training')
                st['file_losses'].append(loss); st['all_losses'].append(loss); st['step']+=1; st['global_step']+=1; st['batch']=bi+1; executed+=1
                if self.ema: self.ema.update(self.model,st['global_step'])
                del args
                # Exceptional long files: save exact intra-file order/position every <=10 min.
                if time.monotonic()-last_save>=600:
                    st['file_elapsed']+=time.monotonic()-started
                    self.save(); started=time.monotonic(); last_save=started
                if stop_after_batches and executed>=stop_after_batches:
                    st['file_elapsed']+=time.monotonic()-started
                    self.save(); self.manifest('test_paused'); return 75
            if self.device.type=='cuda': torch.cuda.synchronize()
            # Timing covers loading and compute, accumulating across intra-file resumes.
            seconds=st['file_elapsed']+time.monotonic()-started; loss=float(np.mean(st['file_losses']))
            st['times'].append(seconds); st['epoch_losses'].append(loss); st['window_losses'].append(loss)
            self.log('file',file=fi+1,source=path.name,mean_loss=loss,lr=lr,seconds=seconds,steps=num_batches,rss_gib=psutil.Process().memory_info().rss/GIB)
            if len(st['window_losses'])==64 or fi+1==len(self.inputs['files']):
                self.log('window',last_file=fi+1,files=len(st['window_losses']),mean_loss=float(np.mean(st['window_losses'])),lr=lr)
                st['window_losses']=[]
            st.update(file=fi+1,batch=0,order=None,file_elapsed=0.,file_losses=[])
            if st['file']==len(self.inputs['files']):
                absolute_epoch=sum(c['epochs'] for c in self.r['cycles'][:ci])+st['epoch']+1
                self.log('epoch',absolute_epoch=absolute_epoch,mean_loss=float(np.mean(st['epoch_losses'])),lr=lr)
                st.update(epoch=st['epoch']+1,file=0,epoch_losses=[])
                if self.ema and absolute_epoch in self.r['snapshots']: st['pending_snapshot']=absolute_epoch
            self.save()
            self.manifest('running'); del ds,teacher; gc.collect(); completed+=1
            if stop_after_files and completed>=stop_after_files:
                self.save(); self.manifest('test_paused'); return 75
        return 0

    def budget_stop(self):
        self.log('budget_stop',reason='active limit minus configured reserve',limit_hours=self.r['limit_hours'],
                 elapsed_seconds=self.elapsed(),resumable=True)
        print('Бюджет исчерпан (76), обучение НЕ завершено. Увеличьте T3_LIMIT_HOURS и повторите ту же команду с тем же GPUHUB_CKPT.',flush=True)
        self.save(); self.manifest('budget_exhausted'); return 76

