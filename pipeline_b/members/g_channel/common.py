import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[k]='1'
os.environ['POLARS_MAX_THREADS']='1'
os.environ['POLARS_ASYNC_THREAD_COUNT']='1'
os.environ['OMP_NUM_THREADS']='4'
os.environ['MALLOC_CONF']='background_thread:false,narenas:2'
os.environ['_RJEM_MALLOC_CONF']='background_thread:false,narenas:2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys, json, time, hashlib, gc
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
# Pipeline B: the work dir (all intermediate and output files, plus inputs/) and the data root come from the
# environment; originally W was the script directory and D the rented server's data path.
W=Path(os.environ.get('AVITO_G_WORK',str(Path(os.environ.get('AVITO_WORK','work'))/'g_channel'))).resolve()
W.mkdir(parents=True,exist_ok=True)
D=Path(os.environ.get('AVITO_DATA','data'))
F=[f'f{k}' for k in range(1,6)]
KEY=['feed_id','item_id']
def dump(name,data):
    (W/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,columns=None):
    return pl.from_arrow(pq.ParquetFile(p).read(columns=columns,use_threads=False))
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def groupkey(feed,user):return np.where(user>0,user.astype(np.int64),-feed.astype(np.int64))
def userhash(g):
    x=np.asarray(g,dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9);x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)
def z(f,v):
    v=np.asarray(v,dtype=np.float64);_,a,n=np.unique(f,return_index=True,return_counts=True)
    c=v-np.repeat(np.add.reduceat(v,a)/n,n)
    sd=np.sqrt(np.add.reduceat(c*c,a)/np.maximum(n-1,1))
    return c/np.repeat(np.maximum(sd,1e-9),n)
def metric(f,y,s):
    order=np.argsort(f,kind='stable');f,y,s=f[order],y[order],s[order]
    a=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1];b=np.r_[a[1:],len(f)]
    disc=1/np.log2(np.arange(max(b-a))+2);out=np.ones(len(a))
    for j,(l,r) in enumerate(zip(a,b)):
        n=int(y[l:r].sum())
        if n:out[j]=np.dot(y[l:r][np.lexsort((y[l:r],-s[l:r]))],disc[:r-l])/disc[:n].sum()
    return f[a],out
