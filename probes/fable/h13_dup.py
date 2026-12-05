import pyarrow.parquet as pq, numpy as np, glob, os, pandas as pd
D=r"D:\avitoTech\competition\competition"
for sp in ["val","test"]:
    fs=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
    cols=["feed_id","item_id","f1","f5"]+(["target"] if sp=="val" else [])
    df=pd.concat([pq.read_table(f,columns=cols).to_pandas() for f in fs],ignore_index=True)
    n=df.item_id.map(len).values
    d=pd.DataFrame(dict(fid=np.repeat(df.feed_id.values,n)))
    for c in cols[1:]: d[c]=np.concatenate(df[c].values)
    d["k"]=d.groupby(["fid","item_id"]).item_id.transform("size")
    print(sp,"rows",len(d),"dup rows share",(d.k>1).mean(),"feeds with dups",d[d.k>1].fid.nunique(),"/",len(df),"max k",d.k.max())
    if sp=="val":
        print(" CTR dup rows",d[d.k>1].target.mean(),"non-dup",d[d.k==1].target.mean())
        g=d[d.k>1].groupby(["fid","item_id"]).agg(t=("target","sum"),k=("k","first"),f5n=("f5","nunique"),f1n=("f1","nunique"))
        print(" dup groups",len(g),"targets sum dist",g.t.value_counts().to_dict(),"f5 differs",(g.f5n>1).mean(),"f1 differs",(g.f1n>1).mean())
