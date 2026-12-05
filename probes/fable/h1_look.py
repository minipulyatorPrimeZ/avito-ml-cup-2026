import pyarrow.parquet as pq, numpy as np, glob, os, sys, pandas as pd
from scipy.stats import spearmanr
D=r"D:\avitoTech\competition\competition"
def load(sp,cols,n=None):
    fs=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
    if n: fs=fs[:n]
    return pd.concat([pq.read_table(f,columns=cols).to_pandas() for f in fs],ignore_index=True)
for sp in ["val","test"]:
    df=load(sp,["feed_id","timestamp","user_id","item_id","f4","f3","f5","category_id","history__item_id"])
    print(sp,len(df),"ts mod128 zero share",(df.timestamp%128==0).mean(),"uniq ts",df.timestamp.nunique())
    print(" spearman feed_id~ts",spearmanr(df.feed_id,df.timestamp)[0]," feed_id~user",spearmanr(df.feed_id,df.user_id)[0], "user~ts",spearmanr(df.user_id,df.timestamp)[0])
    vc=df[df.user_id!=0].user_id.value_counts()
    print(" users",len(vc),"multi-feed users",(vc>1).sum(),"feeds of multi",vc[vc>1].sum(),"anon feeds",(df.user_id==0).sum())
    it=np.concatenate(df.item_id.values); f4=np.concatenate(df.f4.values); f5=np.concatenate(df.f5.values)
    idx=np.random.RandomState(0).choice(len(it),200000,replace=False)
    print(" spearman item_id~f4",spearmanr(it[idx],f4[idx])[0],"item_id~f5",spearmanr(it[idx],f5[idx])[0], "item_id max",it.max(),"min",it.min())
    hi=np.concatenate(df.history__item_id.values)
    print(" hist item max",hi.max(),"share hist items > cand median",(hi>np.median(it)).mean())
    # f3 const within feed,cat
    bad=0;tot=0
    for c,f in zip(df.category_id.values[:3000],df.f3.values[:3000]):
        s=pd.Series(f).groupby(c).nunique(); bad+=(s>1).sum(); tot+=len(s)
    print(" f3 nonconst groups",bad,tot)
    # f value lattice
    for nm,a in [("f4",f4),("f5",f5)]:
        u=np.unique(a); print(" ",nm,"n unique",len(u),u[:5],u[-3:])
    if sp=="test":
        m=df[df.user_id.isin(vc[vc>1].index)].sort_values(["user_id","timestamp"])
        d=m.groupby("user_id").timestamp.diff().dropna()
        print(" gaps (h) quantiles",np.quantile(d/3600,[0,.1,.25,.5,.75,.9,1]))
