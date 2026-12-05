"""AdamW warmup/cosine and atomic file-boundary restart state."""
import copy, gc, hashlib, json, math, os, random, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from src import data, nn_hist as nh

ACTIVE = {}; AMP = False; STEPS_LIMIT = None


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(obj, indent=2)+'\n'); tmp.replace(path)


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp'); torch.save(obj, tmp); tmp.replace(path)


def loss_fn(scores, args):
    scores = scores.float(); mask, y = args[3], args[4]
    den = y.sum(1)
    rank = (-(y*torch.log_softmax(scores.masked_fill(~mask, -1e9), 1)).sum(1)/den.clamp(min=1)).sum()/(den>0).sum().clamp(min=1)
    return rank+.3*nn.functional.binary_cross_entropy_with_logits(scores[mask], y[mask])


def order_ids(ds, ids, batch, rng):
    order = rng.permutation(ids)
    order = order[np.argsort(ds.lens[order], kind='stable')]
    chunks = [order[i:i+batch] for i in range(0, len(order), batch)]
    return np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])


def ft_order_ids(ds, ids, batch, rng):
    """Canonical nn_bucket: random ties, length buckets, shuffled whole batches.

    Keep the partial batch last, so concatenation cannot merge bucket boundaries.
    Pretraining's existing order_ids is intentionally unchanged for exact resume.
    """
    order = rng.permutation(np.asarray(ids))
    order = order[np.argsort(ds.lens[order], kind='stable')]
    chunks = [order[i:i+batch] for i in range(0, len(order), batch)]
    tail = chunks.pop() if len(chunks[-1]) < batch else None
    chunks = [chunks[i] for i in rng.permutation(len(chunks))]
    if tail is not None: chunks.append(tail)
    return np.concatenate(chunks)


def train_epoch(model, ds, ids, mean, std, batch, device, opt, stats=None, tower=None, ema=None, grad_clip=1.):
    assert tower is None and ema is None
    model.train(); losses=[]
    if not hasattr(opt, 't_schedule'):
        if not hasattr(opt, 't_batch_rng'):
            opt.t_batch_rng = np.random.default_rng(torch.initial_seed())
            opt.t_ft_epoch = 0
        ids = ft_order_ids(ds, ids, batch, opt.t_batch_rng)
        opt.t_ft_epoch += 1
        print('T_FT_BATCH_ORDER', json.dumps(dict(epoch=opt.t_ft_epoch,
              seed=int(torch.initial_seed()), sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
              first_batch_max=int(ds.lens[ids[:batch]].max()),
              last_full_batch_max=int(ds.lens[ids[(len(ids)//batch-1)*batch:(len(ids)//batch)*batch]].max()))), flush=True)
    # FT uses precisely the inherited optimizer; only pretraining has a scheduler.
    for n, (_, args) in enumerate(nh.batches(ds, ids, mean, std, batch, device)):
        if hasattr(opt, 't_schedule'):
            step = opt.t_step; warm, total, peak = opt.t_schedule
            factor = (step+1)/warm if step < warm else .5*(1+math.cos(math.pi*min(1., (step-warm)/max(1,total-warm))))
            for g in opt.param_groups: g['lr'] = peak*factor
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=AMP):
            loss = loss_fn(model(*args[:11]), args)
        assert torch.isfinite(loss), 'nonfinite loss'
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip or 1.)
        assert torch.isfinite(norm), 'nonfinite gradients'
        opt.step()
        if hasattr(opt, 't_step'): opt.t_step += 1
        losses.append(float(loss.detach()))
        if STEPS_LIMIT is not None and n+1 >= STEPS_LIMIT: break
    if stats is not None: stats['steps'] = getattr(opt, 't_step', stats.get('steps',0)+len(losses))
    return float(np.mean(losses))


def pretrain(r, cfg, feats, device, batch):
    files = data.part_files(Path(cfg['data_dir'])/'train')
    selected = np.asarray(ACTIVE['selected'], dtype=int)
    seed=r['nn_seed']; torch.manual_seed(seed); random.seed(seed); rng=np.random.default_rng(seed)
    model=nh.make_model(len(feats), True, r).to(device)
    opt=torch.optim.AdamW(model.parameters(), lr=r['nn_lr'], weight_decay=.01)
    # Exact step count from label eligibility, before training; no estimates in scheduler.
    counts=[]
    for ix in selected:
        raw=__import__('polars').read_parquet(files[ix], columns=['target'])
        counts.append(int((raw['target'].list.sum()>0).sum()))
    total=r['nn_pretrain_epochs']*sum((n+batch-1)//batch for n in counts)
    opt.t_step=0; opt.t_schedule=(3000,total,r['nn_lr'])
    mean=np.asarray(ACTIVE['norm']['mean'],np.float32); std=np.asarray(ACTIVE['norm']['std'],np.float32)
    path=Path(r['nn_pretrain_ckpt']); progress=path.with_suffix('.pt.progress')
    signature=dict(architecture='T-early-fusion-v1', features=feats, files=selected.tolist(), epochs=r['nn_pretrain_epochs'],
                   batch=batch, lr=r['nn_lr'], weight_decay=.01, warmup=3000, total_steps=total, amp=AMP,
                   options=nh.nn_options(r), manifest=ACTIVE['manifest_sha256'])
    if r['id']=='T3':
        signature['architecture']='T3-full-G16r-head-v1'
        signature['branch_balance']=bool(r['t3_balance_branches'])
    ep0=file0=0; times=[]; epoch_losses=[]
    if progress.exists():
        s=torch.load(progress,map_location=device,weights_only=False)
        assert s['signature']==signature, 'resume signature mismatch'
        model.load_state_dict(s['model']); opt.load_state_dict(s['optimizer']); opt.t_step=s['scheduler']['step']
        assert tuple(s['scheduler']['schedule'])==opt.t_schedule
        rng.bit_generator.state=s['rng']; random.setstate(s['python_rng']); torch.set_rng_state(s['torch_rng'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda_rng']])
        ep0,file0=s['epoch'],s['file']; times=s['times']; epoch_losses=s['epoch_losses']
        print('T_RESUMED',ep0,file0,opt.t_step,flush=True)
    print('T_SCHEDULE',json.dumps(signature),flush=True)
    emb=data.open_embeddings(Path(cfg['data_dir'])/'train')
    plan=[(ep,n,ix) for ep in range(ep0,r['nn_pretrain_epochs']) for n,ix in enumerate(selected) if ep!=ep0 or n>=file0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(nh.TrainFile,files[plan[0][2]],cfg,feats,emb) if plan else None
        for i,(ep,n,ix) in enumerate(plan):
            t=time.monotonic(); ds=future.result()
            future=pool.submit(nh.TrainFile,files[plan[i+1][2]],cfg,feats,emb) if i+1<len(plan) else None
            order=order_ids(ds,np.arange(len(ds.lens)),batch,rng)
            loss=train_epoch(model,ds,order,mean,std,batch,device,opt,grad_clip=1.)
            if device.type=='cuda': torch.cuda.synchronize()
            seconds=time.monotonic()-t;times.append(seconds);epoch_losses.append([ep,n,loss])
            next_ep,next_file=(ep+1,0) if n+1==len(selected) else (ep,n+1)
            save(progress,dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),
                 scheduler=dict(step=opt.t_step,schedule=opt.t_schedule),rng=rng.bit_generator.state,
                 python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                 epoch=next_ep,file=next_file,times=times,epoch_losses=epoch_losses))
            print(f'pretrain epoch={ep+1} file={n+1}/{len(selected)} source={ix} feeds={len(ds.lens)} seconds={seconds:.3f} loss={loss:.7f} step={opt.t_step}',flush=True)
            atomic_json(path.parent/'progress.json',dict(epoch=next_ep,file=next_file,step=opt.t_step,seconds_per_file=float(np.mean(times[-32:])),updated=time.time()))
            del ds; gc.collect()
            if time.time()>=float(os.environ.get('NN_STOP_AT','inf')) or (path.parent/'STOP').exists():
                print('T_PAUSED checkpoint saved',flush=True);raise SystemExit(75)
    save(path,dict(state_dict=model.cpu().state_dict(),features=feats,files=selected.tolist(),file_seconds=times,
         epochs=r['nn_pretrain_epochs'],nn_options=nh.nn_options(r),a2_arm='P0',a2_manifest_sha256=ACTIVE['manifest_sha256'],a2_normalization=ACTIVE['norm']))
    # Keep the complete optimizer state available for audit and continuation.
    print('T_PRETRAIN_COMPLETE',str(path),flush=True)
    return path


def predict(model, ds, ids, mean, std, batch, device, predict_batches=None):
    """Bucket inference, restoring precisely the requested feed/candidate order."""
    ids=np.asarray(ids);order=ids[np.argsort(ds.lens[ids],kind='stable')]
    offsets=np.r_[0,np.cumsum(ds.lens[ids])];dest=dict(zip(ids,offsets[:-1]))
    result=np.empty(int(offsets[-1]),np.float32);model.eval()
    with torch.no_grad():
        def score(args):
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=AMP):
                return model(*args).float().cpu().numpy()
        if predict_batches is None:
            batches = ((ii, score(args)) for ii, args in nh.batches(ds, order, mean, std, batch, device))
        else:
            batches = predict_batches(ds, order, mean, std, batch, device, score)
        for ii, scores in batches:
            for j,fid in enumerate(ii):result[dest[fid]:dest[fid]+ds.lens[fid]]=scores[j,:ds.lens[fid]]
    return result
