import os,sys
os.environ["OMP_NUM_THREADS"]="4"
import numpy as np, pandas as pd, torch
sys.path.insert(0,r"D:\avitoTech\competition")
from common import ndcg_per_feed
torch.set_num_threads(4)
d=pd.read_parquet(r"D:\avitoTech\tmp\fable\cache\h8.parquet")
d=d[~np.isnan(d.z)].reset_index(drop=True)
h=d.dt.values/3600; m=d.m.values
st=np.zeros(len(d),np.int64)             # 0 неизвестно
st[(m>=1)&(h<=1)]=1; st[(m>=1)&(h>1)&(h<=6)]=2; st[(m>=1)&(h>6)&(h<=24)]=3; st[(m>=1)&(h>24)]=4
st[(m==0)&(h<=1)]=5; st[(m==0)&(h>1)&(h<=24)]=6; st[(m==0)&(h>24)]=7
NM=["неизв","нов,≤1ч","нов,1-6ч","нов,6-24ч","нов,>24ч","нет нов,≤1ч","нет нов,1-24ч","нет нов,>24ч"]
d["st"]=st
ff=d.drop_duplicates("fid")
print("лент",len(ff),"; доли состояний:",dict(zip(NM,np.round(ff.st.value_counts(normalize=True).sort_index().values,3))))
print("медиана m при m>=1:",ff[ff.m>=1].m.median())
# сырые факты: CTR кандидата той же категории, что последнее событие, / CTR остальных, по состояниям (случайные ленты и все)
for nm,sub in [("все",d),("q>0.9",d[d.q>0.9])]:
    r=sub.groupby(["st","x0"]).y.mean().unstack()
    print(nm,"CTR(кат=посл.событие)/CTR(иначе):",dict(zip(NM,np.round((r[1.0]/r[0.0]).values,2))))
# условный логит
fidc,inv=np.unique(d.fid.values,return_inverse=True)
tr=(d.file.values//16)%2==0; te=~tr
posb=np.minimum(d.pos.values,59)+60*(d.q.values>0.5)
X=d[["x0","x1","x2","x3","x4"]].values.astype(np.float32)
X=np.concatenate([X,(d.f1.values-0.5)[:,None],(d.f3.values-0.5)[:,None]],1).astype(np.float32)
zt=torch.tensor((d.z.values-d.groupby("fid").z.transform("mean").values).astype(np.float32)); Xt=torch.tensor(X); yt=torch.tensor(d.y.values.astype(np.float32))
it=torch.tensor(inv); pt=torch.tensor(posb); stt=torch.tensor(st); NF=len(fidc)
def fit(mode):
    S=8 if mode in("full","scale") else 1; S2=8 if mode in("full","feat") else 1
    a=torch.ones(S,requires_grad=True); th=torch.zeros(S2,X.shape[1],requires_grad=True); b=torch.zeros(120,requires_grad=True)
    def logit():
        sa=a[stt] if S>1 else a[0]; t=th[stt] if S2>1 else th[0]
        l=sa*zt+b[pt]
        if mode!="base": l=l+(Xt*t).sum(1)
        return l
    def loss(mask):
        l=logit()
        mx=torch.full((NF,),-1e9).scatter_reduce(0,it,l,"amax"); e=torch.zeros(NF).index_add_(0,it,torch.exp(l-mx[it])); lse=mx+torch.log(e)
        ll=(l-lse[it])*yt
        return -(ll[mask]).sum()/yt[mask].sum(), l
    opt=torch.optim.LBFGS([a,th,b],max_iter=60,history_size=20,line_search_fn="strong_wolfe")
    mtr=torch.tensor(tr); mte=torch.tensor(te)
    def cl():
        opt.zero_grad(); L,_=loss(mtr); L.backward(); return L
    for _ in range(3): opt.step(cl)
    with torch.no_grad():
        Ltr,_=loss(mtr); Lte,l=loss(mte)
    return Ltr.item(),Lte.item(),l.numpy(),a.detach().numpy(),th.detach().numpy()
res={}
for mode in ["base","agn","scale","feat","full"]:
    res[mode]=fit(mode); print(mode,"CE/клик train %.5f test %.5f"%res[mode][:2],flush=True)
print("масштаб скора по состояниям (scale):",dict(zip(NM,np.round(res["scale"][3],3))))
print("веса [кат=посл1, посл2-3, доля5, доля20, доля всех, f1, f3] по состояниям (feat):")
for k in range(8): print("  ",NM[k],np.round(res["feat"][4][k],3))
# NDCG на случайных лентах отложенной половины, без позиции (как в val/test): логит минус b(pos)
sel=te&(d.q.values>0.9)
def nd(mode):
    l=res[mode][2]
    # убрать b(pos): пересчитать без него нельзя из l напрямую -> считаем по компонентам
    return l
import warnings; warnings.filterwarnings("ignore")
def score(mode):
    a,th=res[mode][3],res[mode][4]
    sa=a[st] if len(a)>1 else a[0]; t=th[st] if len(th)>1 else th[0]
    s=sa*zt.numpy()
    if mode!="base": s=s+(X*t).sum(1)
    return s
base=None
for mode in ["base","agn","scale","feat","full"]:
    f,v=ndcg_per_feed(d.fid.values[sel],score(mode)[sel],d.y.values[sel]); v=pd.Series(v,index=f)
    if base is None: base=v; print("NDCG q>0.9 отлож.: base %.5f (лент %d)"%(v.mean(),len(v)))
    else:
        df=(v-base); print(" %s − base: %+.5f ± %.5f"%(mode,df.mean(),df.std()/len(df)**.5))
    res[mode]=res[mode]+(v,)
df=res["full"][-1]-res["agn"][-1]; print("full − agn (ценность знания времени): %+.5f ± %.5f"%(df.mean(),df.std()/len(df)**.5))
df=res["feat"][-1]-res["agn"][-1]; print("feat − agn: %+.5f ± %.5f"%(df.mean(),df.std()/len(df)**.5))
