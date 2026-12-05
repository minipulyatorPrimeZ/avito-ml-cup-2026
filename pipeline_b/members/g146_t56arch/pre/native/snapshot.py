"""Resumable raw P0 zero-shot; exact R8LINE-zero-v1 columns and key order."""
import gc
import json
import time
from pathlib import Path
import numpy as np
import polars as pl
import torch


class PredictionPause(Exception):
    def __init__(self,code): self.code=code


def canonical_frame(raw,split,manifest):
    cols=['item_id']+(['target'] if split=='val' else [])+['f1']
    frame=raw.select('feed_id','user_id',*cols).with_columns(
        pl.int_ranges(0,pl.col('item_id').list.len()).alias('cand_idx')).explode(cols+['cand_idx'])
    schema={'feed_id':pl.Int32,'item_id':pl.Int32,'user_id':pl.Int32,'cand_idx':pl.Int64}
    if split=='val': schema['target']=pl.Int8
    schema.update(f1=pl.Float32,score=pl.Float32)
    frame=frame.with_columns(pl.lit(0,dtype=pl.Float32).alias('score'))
    if split=='val':
        frame=frame.join(manifest.select('feed_id','es_release'),on='feed_id',how='left',validate='m:1',maintain_order='left').rename({'es_release':'_es'})
        if frame['_es'].null_count(): raise RuntimeError('Unknown val feed in release mask')
        schema['_es']=pl.Boolean
    return frame.select(list(schema)).cast(schema)


def predict(trainer,checkpoint,variant,split,dest,epoch):
    # Import the running entry point, including its STOP flag, without a second runtime.
    import sys
    rt=sys.modules[trainer.__class__.__module__]
    digest=rt.sha(checkpoint);meta_path=dest.with_suffix('.json')
    if dest.exists() and meta_path.exists():
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if meta['checkpoint_sha256']!=digest:
            rt.resume_v2.mismatch('prediction.'+str(dest)+'.checkpoint_sha256',meta['checkpoint_sha256'],digest)
        if meta['sha256']!=rt.sha(dest):
            rt.resume_v2.mismatch('prediction.'+str(dest)+'.sha256',meta['sha256'],rt.sha(dest))
        return
    parts=dest.with_suffix('.parts'); parts.mkdir(parents=True,exist_ok=True)
    signature=dict(checkpoint_sha256=digest,variant=variant,split=split,schema_version='R8LINE-zero-v1',amp=False,tf32=False)
    sig=parts/'signature.json'
    if sig.exists():
        for field,a,b in rt.resume_v2.differences(json.loads(sig.read_text(encoding='utf-8')),signature,'prediction.parts'):
            rt.resume_v2.mismatch(field,a,b)
    rt.atomic(sig,signature)
    source=trainer.inputs['splits'][split]; files=rt.data.part_files(source)
    if not files: raise RuntimeError(f'No raw prediction files for {split}')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    opts=state.get('nn_options',{})
    snap_recipe=dict(transformer=dict(width=int(opts.get('nn_d',128)),layers=int(opts.get('nn_layers',4)),heads=int(opts.get('nn_heads',4)),ffn=4*int(opts.get('nn_d',128))))
    if opts.get('arch','t3')!='t3': snap_recipe['arch']=opts['arch']
    elif opts.get('postset'): snap_recipe['arch']='postset'
    if opts.get('cat_rel'): snap_recipe['cat_rel']=1
    if opts.get('dual_hm'): snap_recipe['dual_hm']=1
    model=rt.build_model(snap_recipe,len(trainer.inputs['feats'])).to(trainer.device).eval()
    model.load_state_dict(state['state_dict'],strict=True); del state
    started=time.monotonic(); old_tf32=torch.backends.cuda.matmul.allow_tf32
    batch=32 if trainer.device.type=='cuda' else 2
    torch.backends.cuda.matmul.allow_tf32=False
    def pause():
        if rt.STOP: raise PredictionPause(75)
        if trainer.elapsed()>=(trainer.r['limit_hours']-trainer.r['reserve_hours'])*3600: raise PredictionPause(76)
    try:
        for path in files:
            pause(); part=parts/path.name
            receipt=part.with_suffix('.json')
            if part.exists() and receipt.exists():
                if rt.sha(part)!=json.loads(receipt.read_text())['sha256']: raise RuntimeError('Prediction part SHA mismatch')
                continue
            raw=pl.read_parquet(path).sort('feed_id')
            ds=rt.nh.FeedData.__new__(rt.nh.FeedData)
            ds.raw,ds.feats,ds.common,ds.x,ds.pos_tower=raw,trainer.inputs['feats'],True,None,False
            ds.lens=raw['item_id'].list.len().to_numpy().astype(np.int64)
            ds.offset=np.r_[0,np.cumsum(ds.lens)]
            ds.cidx=raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
            ds.cat=raw['category_id'].explode().to_numpy().astype(np.int64)
            ds.common_x=raw.select([pl.col(f'f{i}').explode() for i in range(1,6)]).cast(pl.Float32).to_numpy()
            ds.frame=canonical_frame(raw,split,trainer.inputs['manifest'])
            ds.emb=rt.data.open_embeddings(source)
            try:
                ds._prep(); ids=np.argsort(ds.lens,kind='stable'); pred=np.empty(int(ds.offset[-1]),np.float32)
                with torch.inference_mode():
                    for n in range(0,len(ids),batch):
                        pause(); ii=ids[n:n+batch]
                        args=[v.to(trainer.device) for v in ds.batch(ii,trainer.inputs['norm']['mean'],trainer.inputs['norm']['std'])]
                        scores=model(*args).float().cpu().numpy()
                        for j,k in enumerate(ii): pred[ds.offset[k]:ds.offset[k+1]]=scores[j,:ds.lens[k]]
                        del args,scores
                if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite zero-shot score')
                frame=ds.frame.with_columns(pl.Series('score',pred))
                tmp=part.with_suffix('.tmp'); frame.write_parquet(tmp); tmp.replace(part)
                rt.atomic(receipt,dict(sha256=rt.sha(part)))
                del frame,pred
            finally:
                ds.emb._mmap.close(); del ds,raw; gc.collect()
        pause()
        frame=pl.concat([pl.read_parquet(parts/p.name) for p in files]).sort('feed_id','cand_idx')
        if frame.select('feed_id','item_id').is_duplicated().any(): raise RuntimeError('Duplicate prediction keys')
        if not frame['score'].is_finite().all(): raise RuntimeError('Nonfinite joined scores')
        if dest.exists():
            if not frame.equals(pl.read_parquet(dest)):
                rt.resume_v2.mismatch('prediction.'+str(dest)+'.uncommitted_scores','existing scores','recomputed scores differ; preserved existing file')
        else:
            tmp=dest.with_suffix('.parquet.tmp');frame.write_parquet(tmp);tmp.replace(dest)
        rt.atomic(meta_path,dict(who='gleb',epoch=epoch,**signature,sha256=rt.sha(dest),size=dest.stat().st_size,
            rows=len(frame),feeds=frame['feed_id'].n_unique(),schema={k:str(v) for k,v in frame.schema.items()},
            key_order=['feed_id','cand_idx'],device=trainer.device.type,batch=batch,seconds=time.monotonic()-started,
            release_manifest_sha256=trainer.inputs['manifest_sha256']))
    finally:
        torch.backends.cuda.matmul.allow_tf32=old_tf32
        del model;gc.collect()
