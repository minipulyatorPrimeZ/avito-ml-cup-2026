# признаки "групп" (равенство f2 = локация, f1 = микрокатегория) поверх ансамбля, LGB-остаток, CV по лентам
import os,sys
os.environ["OMP_NUM_THREADS"]="4"
import pyarrow.parquet as pq, numpy as np, glob, pandas as pd, lightgbm as lgb
sys.path.insert(0,r"D:\avitoTech\competition")
from common import ndcg_per_feed
D=r"D:\avitoTech\competition\competition"; R=r"D:\avitoTech\competition\runs"
fs=sorted(glob.glob(os.path.join(D,"val","impressions","*.parquet")))
df=pd.concat([pq.read_table(f,columns=["feed_id","timestamp","item_id","category_id","f1","f2","f3","f4","f5","target"]).to_pandas() for f in fs],ignore_index=True)
n=df.item_id.map(len).values
d=pd.DataFrame(dict(fid=np.repeat(df.feed_id.values,n),day=np.repeat(((df.timestamp.values.astype(np.int64)+3*3600)//86400-20702),n)))
for c in ["item_id","category_id","f1","f2","f3","f4","f5","target"]: d[c]=np.concatenate(df[c].values)
d=d.drop_duplicates(["fid","item_id"]).reset_index(drop=True)
z=0
for r in ["nn_pair12_imlp_s45","nn_cv_imlp_s46","nn_cv_e12s4","nn_pair12_s36"]:
    p=pq.read_table(os.path.join(R,r,"val_pred.parquet"),columns=["feed_id","item_id","score"]).to_pandas().drop_duplicates(["feed_id","item_id"]).set_index(["feed_id","item_id"]).score
    s=p.reindex(pd.MultiIndex.from_arrays([d.fid,d.item_id])).values
    g=pd.Series(s).groupby(d.fid.values); z=z+(s-g.transform("mean").values)/(g.transform("std").values+1e-9)
d["z"]=z/4
G=d.groupby("fid"); d["nf"]=G.item_id.transform("size")
# база: логит ~ k*z ; подберём k по CE
def lsm(s):
    e=np.exp(s-pd.Series(s).groupby(d.fid.values).transform("max").values); return np.log(e/pd.Series(e).groupby(d.fid.values).transform("sum").values)
best=min(np.arange(0.6,2.6,0.2),key=lambda k:-(lsm(k*d.z.values)*d.target.values).sum()); print("k",best)
d["init"]=lsm(best*d.z.values)
# контекст (контроль)
ctx=["f1","f2","f3","f4","f5","nf","z"]
for f in ["f1","f4","f5"]:
    d[f+"_zf"]=(d[f]-G[f].transform("mean"))/(G[f].transform("std")+1e-6); ctx.append(f+"_zf")
d["cat_sh"]=d.groupby(["fid","category_id"]).item_id.transform("size")/d.nf; ctx.append("cat_sh")
# группы
g2=d.groupby(["fid","f2"]); d["g2_sh"]=g2.item_id.transform("size")/d.nf
d["g2_n"]=d.groupby("fid").f2.transform("nunique"); d["g2_rank"]=d.groupby("fid").g2_sh.rank(method="dense",ascending=False)
d["g2_zero"]=(d.f2==0).astype(int)
d["g2_zmean"]=g2.z.transform("mean"); d["g2_zrel"]=d.z-d.g2_zmean
d["g2c_sh"]=d.groupby(["fid","f2","category_id"]).item_id.transform("size")/d.groupby(["fid","category_id"]).item_id.transform("size")
for f in ["f4","f5","f1"]:
    gg=d.groupby(["fid","f2"])[f]; d[f+"_z2"]=(d[f]-gg.transform("mean"))/(gg.transform("std").fillna(0)+1e-3)
g1=d.groupby(["fid","category_id","f1"]); d["g1_n"]=g1.item_id.transform("size"); d["g1_sh"]=d.g1_n/d.groupby(["fid","category_id"]).item_id.transform("size")
d["g1_min"]=(d.f1<0.018).astype(int)
d["g1_zrel"]=d.z-g1.z.transform("mean")
gc=d.groupby(["fid","category_id"]); d["c_zrel"]=d.z-gc.z.transform("mean")
for f in ["f4","f5"]:
    d[f+"_zc"]=(d[f]-gc[f].transform("mean"))/(gc[f].transform("std").fillna(0)+1e-3)
d["f1_rc"]=gc.f1.rank(pct=True)
grp=["g2_sh","g2_n","g2_rank","g2_zero","g2_zmean","g2_zrel","g2c_sh","f4_z2","f5_z2","f1_z2","g1_n","g1_sh","g1_min","g1_zrel"]
catx=["c_zrel","f4_zc","f5_zc","f1_rc"]
fids=d.fid.unique(); rs=np.random.RandomState(0); fold=pd.Series(rs.randint(0,4,len(fids)),index=fids).reindex(d.fid).values
def run(feats,seed=0):
    out=np.zeros(len(d))
    for k in range(4):
        tr=fold!=k; te=~tr
        ds=lgb.Dataset(d.loc[tr,feats],d.target[tr],init_score=d.init[tr])
        m=lgb.train(dict(objective="binary",learning_rate=0.03,num_leaves=15,min_data_in_leaf=200,feature_fraction=0.7,bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=4,seed=seed),ds,200)
        out[te]=m.predict(d.loc[te,feats],raw_score=True)
    return d.init.values+out
def nd(s):
    f,v=ndcg_per_feed(d.fid.values,s,d.target.values); return pd.Series(v,index=f)
dayf=d.drop_duplicates("fid").set_index("fid").day
b0=nd(d.init.values); print("база ансамбль 4 сетей: %.5f"%b0.mean())
c=nd(run(ctx)); 
def rep(nm,v,ref):
    x=v-ref; print("%-28s %+.5f ± %.5f  (д16 %+.4f, д18 %+.4f)"%(nm,x.mean(),x.std()/len(x)**.5,x[dayf.reindex(x.index)==16].mean(),x[dayf.reindex(x.index)==18].mean()),flush=True)
rep("контекст − база",c,b0)
for nm,fe in [("+категория-внутри",ctx+catx),("+группы f2/f1",ctx+grp),("+всё",ctx+catx+grp)]:
    rep(nm+" − контекст",nd(run(fe)),c)
