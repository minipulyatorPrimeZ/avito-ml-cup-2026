# карта "товар -> id локации" по равенству f2 внутри ленты (union-find по всем частям)
import os
os.environ["OMP_NUM_THREADS"]="4"
import pyarrow.parquet as pq, numpy as np, glob, time, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=r"D:\avitoTech\competition\competition"; OUT=r"D:\avitoTech\tmp\fable\cache\h_geo.npz"
N=111_400_000
SPEC=np.array([0.0,0.015625,0.984375],dtype=np.float32)
ea=[];eb=[];T0=time.time();nrow=0;nspec=0
fs=[]
for sp in ["train","val","test"]: fs+=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
for i,f in enumerate(fs):
    tb=pq.read_table(f,columns=["item_id","f2"])
    col=tb.column("item_id").combine_chunks(); off=col.offsets.to_numpy()
    it=col.values.to_numpy(); f2=tb.column("f2").combine_chunks().values.to_numpy()
    fid=np.repeat(np.arange(len(off)-1),np.diff(off))
    ok=~np.isin(f2,SPEC); nrow+=len(it); nspec+=(~ok).sum()
    it=it[ok];f2=f2[ok];fid=fid[ok]
    o=np.lexsort((f2,fid)); it=it[o];f2=f2[o];fid=fid[o]
    m=(fid[1:]==fid[:-1])&(f2[1:]==f2[:-1])&(it[1:]!=it[:-1])
    ea.append(it[:-1][m].astype(np.int32)); eb.append(it[1:][m].astype(np.int32))
    if i%64==0: print(i,len(fs),round(time.time()-T0),"s edges",sum(map(len,ea)),flush=True)
ea=np.concatenate(ea);eb=np.concatenate(eb)
print("rows",nrow,"special share",nspec/nrow,"edges",len(ea),flush=True)
g=coo_matrix((np.ones(len(ea),dtype=np.bool_),(ea,eb)),shape=(N,N)).tocsr()
del ea,eb
nc,lab=connected_components(g,directed=False)
print("components",nc,round(time.time()-T0),flush=True)
deg=np.diff(g.indptr)+np.bincount(g.indices,minlength=N)
has=deg>0
sz=np.bincount(lab[has]); 
order=np.argsort(-sz); print("items with loc",has.sum(),"nontrivial comps",(sz>0).sum(),"top sizes",sz[order[:15]], "share top1",sz[order[0]]/has.sum(),flush=True)
lab=np.where(has,lab,-1).astype(np.int32)
np.savez(OUT+".tmp.npz",lab=lab); os.replace(OUT+".tmp.npz",OUT)
print("done",round(time.time()-T0))
