import os,sys
os.environ["OMP_NUM_THREADS"]="4"
import pyarrow.parquet as pq, numpy as np, glob, pandas as pd, lightgbm as lgb
sys.path.insert(0,r"D:\avitoTech\competition")
from common import ndcg_per_feed
D=r"D:\avitoTech\competition\competition"; R=r"D:\avitoTech\competition\runs"; SH=27
z=np.load(r"D:\avitoTech\tmp\fable\cache\h11_seq.npz"); keys=z["keys"]; M=z["M"].astype(np.float32)
N=111_400_000; cnt=np.zeros(N,np.float32); cnt[z["cnt_items"]]=z["cnt_vals"]
rows=[]
for f in sorted(glob.glob(os.path.join(D,"val","impressions","*.parquet"))):
    tb=pq.read_table(f,columns=["feed_id","timestamp","item_id","target","f1","f2","f3","f4","f5","history__item_id"]).to_pandas()
    for r in tb.itertuples(index=False):
        c=np.asarray(r.item_id,dtype=np.int64); h=np.asarray(r.history__item_id,dtype=np.int64)
        F=np.zeros((len(c),10),np.float32)
        if len(h):
            hu,first=np.unique(h,return_index=True)
            k=((c[:,None]<<SH)|hu[None,:]).ravel(); j=np.searchsorted(keys,k); j[j>=len(keys)]=0; g=keys[j]==k
            if g.any():
                W=np.zeros((len(k),4),np.float32); W[g]=M[j[g]]
                nrm=1/np.sqrt((cnt[c][:,None]+5)*(cnt[hu][None,:]+5))
                W=W.reshape(len(c),len(hu),4)*nrm[:,:,None]
                rec=(first<10)[None,:,None]
                near=W[:,:,0]+W[:,:,2]; far=W[:,:,1]+W[:,:,3]
                F[:,0]=near.sum(1);F[:,1]=far.sum(1);F[:,2]=near.max(1);F[:,3]=far.max(1)
                F[:,4]=(near*rec[:,:,0]).sum(1);F[:,5]=(far*rec[:,:,0]).sum(1)
                F[:,6]=(W[:,:,0]+W[:,:,1]).sum(1);F[:,7]=(W[:,:,2]+W[:,:,3]).sum(1)
                F[:,8]=((near+far)/(1+first[None,:])).sum(1)
        F[:,9]=np.log1p(cnt[c])
        d=pd.DataFrame(F,columns=["s%d"%i for i in range(10)])
        d["fid"]=r.feed_id; d["day"]=(int(r.timestamp)+3*3600)//86400-20702; d["item_id"]=c; d["target"]=r.target
        for q in ["f1","f2","f3","f4","f5"]: d[q]=getattr(r,q)
        rows.append(d)
d=pd.concat(rows,ignore_index=True).drop_duplicates(["fid","item_id"]).reset_index(drop=True)
zz=0
for r in ["nn_pair12_imlp_s45","nn_cv_imlp_s46","nn_cv_e12s4","nn_pair12_s36"]:
    p=pq.read_table(os.path.join(R,r,"val_pred.parquet"),columns=["feed_id","item_id","score"]).to_pandas().drop_duplicates(["feed_id","item_id"]).set_index(["feed_id","item_id"]).score
    s=p.reindex(pd.MultiIndex.from_arrays([d.fid,d.item_id])).values
    g=pd.Series(s).groupby(d.fid.values); zz=zz+(s-g.transform("mean").values)/(g.transform("std").values+1e-9)
d["z"]=zz/4; d["nf"]=d.groupby("fid").item_id.transform("size")
e=np.exp(d.z-d.groupby("fid").z.transform("max")); d["init"]=np.log(e/e.groupby(d.fid).transform("sum"))
d["p"]=np.exp(d.init)
any_=(d.s0+d.s1)>0
print("покрытие: строк %.3f, позитивов %.3f; near>0: строк %.3f, позитивов %.3f"%(any_.mean(),any_[d.target>0].mean(),(d.s0>0).mean(),(d.s0>0)[d.target>0].mean()))
# калибровка факт/ожидание
for nm,m in [("нет связи",~any_),("только far",any_&(d.s0==0)),("near>0",d.s0>0)]:
    print(" %-10s факт/ожид %.3f (кликов %d)"%(nm,d.target[m].sum()/d.p[m].sum(),d.target[m].sum()))
qq=d[d.s0>0]; qb=pd.qcut(qq.s0,4,duplicates="drop"); print(" near по квартилям факт/ожид:",(qq.groupby(qb,observed=True).target.sum()/qq.groupby(qb,observed=True).p.sum()).round(3).values)
ctx=["f1","f2","f3","f4","f5","nf","z"]; seq=["s%d"%i for i in range(10)]
for s in seq[:9]: d[s+"z"]=d[s]-d.groupby("fid")[s].transform("mean")
seq+= [s+"z" for s in seq[:9]]
fids=d.fid.unique(); rs=np.random.RandomState(0); fold=pd.Series(rs.randint(0,4,len(fids)),index=fids).reindex(d.fid).values
def run(feats):
    out=np.zeros(len(d))
    for k in range(4):
        tr=fold!=k; te=~tr
        m=lgb.train(dict(objective="binary",learning_rate=0.03,num_leaves=15,min_data_in_leaf=200,feature_fraction=0.7,bagging_fraction=0.7,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=4),lgb.Dataset(d.loc[tr,feats],d.target[tr],init_score=d.init[tr]),200)
        out[te]=m.predict(d.loc[te,feats],raw_score=True)
    return d.init.values+out
def nd(s):
    f,v=ndcg_per_feed(d.fid.values,s,d.target.values); return pd.Series(v,index=f)
dayf=d.drop_duplicates("fid").set_index("fid").day
def rep(nm,v,ref):
    x=v-ref; print("%-28s %+.5f ± %.5f  (д16 %+.4f, д18 %+.4f)"%(nm,x.mean(),x.std()/len(x)**.5,x[dayf.reindex(x.index)==16].mean(),x[dayf.reindex(x.index)==18].mean()),flush=True)
b0=nd(d.init.values); print("база %.5f"%b0.mean()); c=nd(run(ctx)); rep("контекст − база",c,b0); rep("+seq − контекст",nd(run(ctx+seq)),c)
# однопараметрическая: z + lam*log1p(K*s0z)
for lam in [0.05,0.1,0.2,0.4]:
    rep("z+%.2f*log1p(50*near)"%lam,nd(d.z.values+lam*np.log1p(50*d.s0.values)),b0)
