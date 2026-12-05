import pyarrow.parquet as pq, numpy as np, glob, os, sys, pandas as pd, json
D=r"D:\avitoTech\competition\competition"
sp="val"
fs=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
df=pd.concat([pq.read_table(f,columns=["feed_id","timestamp","user_id","item_id","item_id__embedding_idx","category_id","f1","f2","f3","target"]).to_pandas() for f in fs],ignore_index=True)
n=df.item_id.map(len).values
fid=np.repeat(np.arange(len(df)),n)
it=np.concatenate(df.item_id.values); f2=np.concatenate(df.f2.values); f1=np.concatenate(df.f1.values); cat=np.concatenate(df.category_id.values); y=np.concatenate(df.target.values); ei=np.concatenate(df.item_id__embedding_idx.values)
print("rows",len(it),"f2 unique",len(np.unique(f2)),"f1 unique",len(np.unique(f1)))
vc=pd.Series(f2).value_counts(); print("top f2 values\n",vc.head(8))
d=pd.DataFrame(dict(fid=fid,it=it,f2=f2,cat=cat,y=y))
g=d.groupby(["fid","f2"]).size()
print("f2 groups per feed: mean",g.groupby(level=0).size().mean(),"cands per feed",n.mean())
print("share of rows in group size>=2:",(d.groupby(["fid","f2"]).it.transform("size")>=2).mean())
# same item in different feeds: f2 differs?
s=d.groupby("it").f2.agg(["nunique","size"]); s=s[s["size"]>1]
print("items in >=2 feeds",len(s),"share with >1 distinct f2",(s["nunique"]>1).mean())
# CTR by f2 bins
d["gsz"]=d.groupby(["fid","f2"]).it.transform("size"); d["nf"]=d.groupby("fid").it.transform("size")
d["gshare"]=d.gsz/d.nf
print("CTR by f2==0:",d[d.f2==0].y.mean(),"f2==max:",d[d.f2>0.984].y.mean(),"other:",d[(d.f2>0)&(d.f2<0.984)].y.mean())
print(d.groupby(pd.cut(d.gshare,[0,.02,.05,.1,.2,.4,.7,1])).y.agg(["mean","size"]))
# embedding geo test
meta=json.load(open(os.path.join(D,sp,"item_embeddings","data.meta")))
E=np.memmap(os.path.join(D,sp,"item_embeddings","data.memmap"),dtype=meta["dtype"],mode="r",shape=tuple(meta["shape"]))
E=np.asarray(E).astype(np.float32); E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
rs=np.random.RandomState(0)
same=[];diff=[]
starts=np.concatenate([[0],np.cumsum(n)])
for k in rs.choice(len(df),3000,replace=False):
    a,b=starts[k],starts[k+1]
    if b-a<10: continue
    m=(f2[a:b]>0)&(f2[a:b]<0.984)
    idx=np.arange(a,b)[m]
    if len(idx)<6: continue
    e=E[ei[idx]]; C=e@e.T
    sc=cat[idx][:,None]==cat[idx][None,:]; sf=f2[idx][:,None]==f2[idx][None,:]
    iu=np.triu_indices(len(idx),1)
    c=C[iu]; sc=sc[iu]; sf=sf[iu]
    same.append(c[sc&sf]); diff.append(c[sc&~sf])
same=np.concatenate(same); diff=np.concatenate(diff)
print("same cat: cos same-f2 mean %.4f (n=%d)  diff-f2 mean %.4f (n=%d)"%(same.mean(),len(same),diff.mean(),len(diff)))
