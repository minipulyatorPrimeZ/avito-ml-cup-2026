import pyarrow.parquet as pq, numpy as np, glob, os, pandas as pd
D=r"D:\avitoTech\competition\competition"
fs=sorted(glob.glob(os.path.join(D,"val","impressions","*.parquet")))
df=pd.concat([pq.read_table(f,columns=["feed_id","item_id","category_id","f1","f2","f3","f4","f5","target"]).to_pandas() for f in fs[:32]],ignore_index=True)
n=df.item_id.map(len).values
d=pd.DataFrame(dict(fid=np.repeat(df.feed_id.values,n)))
for c in ["item_id","category_id","f1","f2","f3","f4","f5","target"]: d[c]=np.concatenate(df[c].values)
for f in ["f1","f4","f5"]:
    sz=d.groupby(["fid",f])[f].transform("size")
    print(f,"share rows in within-feed groups>=2:",(sz>=2).mean(), " excluding min value:",(sz[d[f]>d[f].min()+1e-6]>=2).mean())
g=d[d.f1>0.018].groupby(["fid","f1"])
s=g.agg(n=("item_id","size"),nc=("category_id","nunique"),nf2=("f2","nunique"),nf3=("f3","nunique"))
s=s[s.n>=2]
print("f1 groups>=2:",len(s),"mean size",s.n.mean(),"share multi-cat",(s.nc>1).mean(),"share multi-f2",(s.nf2>1).mean())
print("f1 min-value share",(d.f1<0.018).mean(),"CTR at min",d[d.f1<0.018].target.mean(),"else",d[d.f1>=0.018].target.mean())
# f1 vs f3: within (feed,cat) spread
d["f1r"]=d.f1-d.f3
print("corr(f1,f3)",np.corrcoef(d.f1,d.f3)[0,1]," std f1 within (feed,cat):",d.groupby(["fid","category_id"]).f1.std().mean())
# same item different feeds: f1 - f3 stable? (item component)
vc=d.item_id.value_counts(); r=d[d.item_id.isin(vc[vc>=2].index)]
print("items>=2 feeds: std of f1 within item",r.groupby("item_id").f1.std().mean(),"std of f1-f3 within item",r.groupby("item_id").f1r.std().mean(),"overall std f1r",d.f1r.std())
print("CTR by f1r decile:",d.groupby(pd.qcut(d.f1r,10,duplicates="drop"),observed=True).target.mean().round(4).values)
