import pyarrow.parquet as pq, numpy as np, glob, os, sys, pandas as pd, json
D=r"D:\avitoTech\competition\competition"
def load(sp):
    fs=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
    df=pd.concat([pq.read_table(f,columns=["feed_id","timestamp","user_id","item_id","category_id","f1","f2","f3","f4","f5"]).to_pandas() for f in fs],ignore_index=True)
    n=df.item_id.map(len).values
    d=pd.DataFrame(dict(fid=np.repeat(df.feed_id.values,n),ts=np.repeat(df.timestamp.values,n),uid=np.repeat(df.user_id.values,n)))
    for c in ["item_id","category_id","f1","f2","f3","f4","f5"]: d[c]=np.concatenate(df[c].values)
    return d
d=pd.concat([load("val"),load("test")],ignore_index=True)
print(len(d))
m=(d.f2>0)
g=d[m].groupby(["fid","f2"])
print("cats per f2 group (mean, share>1):",g.category_id.nunique().mean(),(g.category_id.nunique()>1).mean())
print("f3 per f2 group share>1:",(g.f3.nunique()>1).mean())
gc=d[m].groupby(["fid","category_id"]).f2.nunique(); print("f2 groups per (feed,cat): mean",gc.mean(), "q",gc.quantile([.5,.9,.99]).values)
# consistency across feeds: pairs of items co-occurring in 2+ feeds
d["g"]=d.groupby(["fid","f2"]).ngroup()
# item -> list of feeds; take items in >=2 feeds
vc=d.item_id.value_counts(); rep=d[d.item_id.isin(vc[vc>=2].index)&m][["fid","item_id","g","category_id"]]
j=rep.merge(rep,on="fid"); j=j[j.item_id_x<j.item_id_y]
j["same"]=(j.g_x==j.g_y)
pp=j.groupby(["item_id_x","item_id_y"]).same.agg(["mean","size"]); pp=pp[pp["size"]>=2]
print("item pairs in >=2 common feeds:",len(pp),"always same:",(pp["mean"]==1).mean(),"always diff:",(pp["mean"]==0).mean(),"mixed:",((pp["mean"]>0)&(pp["mean"]<1)).mean())
# same-cat pairs only
j2=j[j.category_id_x==j.category_id_y]; pp2=j2.groupby(["item_id_x","item_id_y"]).same.agg(["mean","size"]); pp2=pp2[pp2["size"]>=2]
print("same-cat pairs:",len(pp2),"always same:",(pp2["mean"]==1).mean(),"always diff:",(pp2["mean"]==0).mean(),"mixed:",((pp2["mean"]>0)&(pp2["mean"]<1)).mean())
# f2==0 : item property or user?
z=d.groupby("item_id").f2.agg(lambda x:(x==0).mean()); z=z[vc[z.index]>=3]
print("items>=3 feeds: share f2==0 always",(z==1).mean(),"never",(z==0).mean(),"mixed",((z>0)&(z<1)).mean())
zu=d.groupby("fid").f2.agg(lambda x:(x==0).mean()); print("feeds: f2==0 share distribution",zu.quantile([.1,.25,.5,.75,.9]).values, "all zero feeds",(zu==1).mean())
print(d[["f1","f2","f3","f4","f5"]].corr(method="spearman").round(3))
# same user two feeds (test multi): f2 of same group stable?
