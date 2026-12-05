"""Immutable soft targets, bound to the ordered feed/item keys of every shard."""
import hashlib,json
from pathlib import Path
import numpy as np
from distill_runtime import soft_kl

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def candidate_hash(raw):
    h=hashlib.sha256()
    for c in ('feed_id','item_id'):
        a=raw[c].explode().to_numpy() if c=='item_id' else raw[c].to_numpy()
        h.update(np.asarray(a,dtype='<i8').tobytes())
    return h.hexdigest()

def verify_manifest(root,files,dataset='gleb-distill-teacher-v1',expected_shards=512):
    root=Path(root); m=json.loads((root/'MANIFEST.json').read_text())
    if not isinstance(dataset,str) or not dataset.startswith('gleb-distill-teacher-') or len(dataset)<=len('gleb-distill-teacher-') or m.get('dataset')!=dataset or not isinstance(m.get('files'),dict):raise RuntimeError('Wrong teacher dataset')
    if expected_shards is not None and len(m['files'])!=expected_shards:raise RuntimeError('Wrong teacher dataset')
    wanted={p.with_suffix('.npz').name for p in files}
    if wanted!=set(m['files']):raise RuntimeError('Teacher/train shard inventory differs')
    for name,spec in m['files'].items():
        path=root/'train'/name
        if not path.is_file() or path.stat().st_size!=spec['size']:raise RuntimeError('Missing/truncated teacher '+name)
    return sha(root/'MANIFEST.json')

def load_teacher(root,source,ds):
    root=Path(root); name=Path(source).with_suffix('.npz').name
    manifest=json.loads((root/'MANIFEST.json').read_text());spec=manifest['files'][name];path=root/'train'/name
    if sha(path)!=spec['sha256']:raise RuntimeError('Teacher file SHA mismatch: '+name)
    with np.load(path,allow_pickle=False) as f:
        if not np.array_equal(f['feed_id'],ds.raw['feed_id'].to_numpy()):raise RuntimeError('Teacher feed order mismatch: '+name)
        if not np.array_equal(f['lens'],ds.lens):raise RuntimeError('Teacher lengths mismatch: '+name)
        digest=candidate_hash(ds.raw)
        if str(f['candidate_hash'])!=digest or spec['candidate_hash']!=digest:raise RuntimeError('Teacher candidate key hash mismatch: '+name)
        scores=f['score'].astype(np.float32)
    if scores.ndim!=1 or len(scores)!=ds.offset[-1] or not np.isfinite(scores).all():raise RuntimeError('Invalid teacher scores: '+name)
    return scores

def teacher_batch(scores,ds,ids,mask,device):
    import torch
    q=np.zeros(tuple(mask.shape),np.float32)
    for j,k in enumerate(ids):q[j,:ds.lens[k]]=scores[ds.offset[k]:ds.offset[k+1]]
    return torch.as_tensor(q,device=device)
