# истинная "свежесть" по парам лент одного пользователя в train -> кэш для h9
import os
os.environ["OMP_NUM_THREADS"]="4"
import pyarrow.parquet as pq, numpy as np, glob, time, ctypes, pandas as pd
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
D=r"D:\avitoTech\competition\competition"; R=r"D:\avitoTech\competition\runs"; C=r"D:\avitoTech\tmp\fable\cache"
fs=sorted(glob.glob(os.path.join(D,"train","impressions","*.parquet")))
T0=time.time()
def lst(tb,c):
    col=tb.column(c).combine_chunks(); return col.offsets.to_numpy(), col.values.to_numpy()
FID=[];UID=[];TS=[];SIG=[];HL=[]
for i,f in enumerate(fs):
    tb=pq.read_table(f,columns=["feed_id","user_id","timestamp","history__item_id"])
    off,h=lst(tb,"history__item_id"); n=np.diff(off)
    sig=np.full((len(n),4),-1,np.int32)
    for k in range(4):
        ok=n>k; sig[ok,k]=h[off[:-1][ok]+k]
    FID.append(tb.column("feed_id").to_numpy());UID.append(tb.column("user_id").to_numpy());TS.append(tb.column("timestamp").to_numpy());SIG.append(sig);HL.append(n)
    if i%100==0: print(i,round(time.time()-T0),flush=True)
FID=np.concatenate(FID);UID=np.concatenate(UID);TS=np.concatenate(TS).astype(np.int64);SIG=np.concatenate(SIG);HL=np.concatenate(HL)
o=np.lexsort((TS,UID)); 
prev=np.full(len(FID),-1,np.int64)
same=(UID[o][1:]==UID[o][:-1])&(TS[o][1:]>TS[o][:-1])&(UID[o][1:]!=0)
prev[o[1:][same]]=o[:-1][same]
print("feeds",len(FID),"with prev",(prev>=0).mean(),flush=True)
pos_of=pd.Series(np.arange(len(FID)),index=FID)
z=np.load(r"D:\avitoTech\feats\rnd.npz"); q=pd.Series(z["q"],index=z["feed_id"])
RUN="nn_pair12_imlp_s45"
out=[]
for fi in range(0,512,16):
    f=fs[fi]
    tb=pq.read_table(f,columns=["feed_id","item_id","category_id","target","pos","f1","f3","history__item_id","history__category_id"])
    off,it=lst(tb,"item_id"); _,cat=lst(tb,"category_id"); _,y=lst(tb,"target"); _,pos=lst(tb,"pos"); _,f1=lst(tb,"f1"); _,f3=lst(tb,"f3")
    hoff,h=lst(tb,"history__item_id"); _,hc=lst(tb,"history__category_id")
    oo=pq.read_table(os.path.join(R,RUN,"oof_train",os.path.basename(f))).to_pandas()
    fid=tb.column("feed_id").to_numpy(); nf=len(fid)
    oo=oo.drop_duplicates(["feed_id","item_id"]).set_index(["feed_id","item_id"]).score
    zz=oo.reindex(pd.MultiIndex.from_arrays([np.repeat(fid,np.diff(off)),it])).values
    assert np.isnan(zz).mean()<0.001
    g=pos_of.reindex(fid).values
    X=np.zeros((len(it),5),np.float32); st_dt=np.full(nf,-1.0); st_m=np.full(nf,-2,np.int32)
    for r in range(nf):
        a,b=off[r],off[r+1]; ha,hb=hoff[r],hoff[r+1]; hh=h[ha:hb]; hcc=hc[ha:hb]; L=hb-ha
        c=cat[a:b]
        if L>0:
            X[a:b,0]=(c==hcc[0])
            X[a:b,1]=(c[:,None]==hcc[None,1:3]).mean(1) if L>=3 else 0
            X[a:b,2]=(c[:,None]==hcc[None,:5]).mean(1)
            X[a:b,3]=(c[:,None]==hcc[None,:20]).mean(1)
            X[a:b,4]=(c[:,None]==hcc[None,:]).mean(1)
        p=prev[g[r]]
        if p>=0:
            st_dt[r]=TS[g[r]]-TS[p]
            s=SIG[p]
            if s[3]>=0 and L>=4:
                w=np.flatnonzero(hh[:L-3]==s[0])
                m=-1
                for i0 in w:
                    if hh[i0+1]==s[1] and hh[i0+2]==s[2] and hh[i0+3]==s[3]: m=i0;break
                st_m[r]=m
            elif HL[p]==0: st_m[r]=L if L<250 else -1
    n=np.diff(off)
    d=dict(fid=np.repeat(fid,n),y=(y>0).astype(np.int8),pos=pos.astype(np.int16),z=zz.astype(np.float32),f1=f1,f3=f3,
           dt=np.repeat(st_dt,n).astype(np.float32),m=np.repeat(st_m,n),q=np.repeat(q.reindex(fid).values,n).astype(np.float32),file=np.full(len(it),fi,np.int16),hl=np.repeat(np.diff(hoff),n).astype(np.int16))
    for k in range(5): d["x%d"%k]=X[:,k]
    out.append(pd.DataFrame(d)); print("oof file",fi,round(time.time()-T0),flush=True)
pd.concat(out,ignore_index=True).to_parquet(os.path.join(C,"h8.parquet"))
print("done",round(time.time()-T0))
