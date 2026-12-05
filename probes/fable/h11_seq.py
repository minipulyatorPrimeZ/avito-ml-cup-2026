# последовательный covis: пары (кандидат val, событие истории val), стоящие рядом (<=8 позиций) в историях train (последняя лента каждого пользователя)
import os
os.environ["OMP_NUM_THREADS"]="4"
import pyarrow.parquet as pq, numpy as np, glob, time, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
D=r"D:\avitoTech\competition\competition"; C=r"D:\avitoTech\tmp\fable\cache"
T0=time.time(); SH=27
def lst(tb,c):
    col=tb.column(c).combine_chunks(); return col.offsets.to_numpy(), col.values.to_numpy()
# нужные ключи из val
keys=[]
for f in sorted(glob.glob(os.path.join(D,"val","impressions","*.parquet"))):
    tb=pq.read_table(f,columns=["item_id","history__item_id"]); o,it=lst(tb,"item_id"); ho,h=lst(tb,"history__item_id")
    for r in range(len(o)-1):
        c=it[o[r]:o[r+1]].astype(np.int64); hh=np.unique(h[ho[r]:ho[r+1]]).astype(np.int64)
        keys.append(((c[:,None]<<SH)|hh[None,:]).ravel())
keys=np.unique(np.concatenate(keys)); print("нужных пар",len(keys),round(time.time()-T0),flush=True)
B=np.zeros(1<<29,np.uint8)   # фильтр 2^32 бит
def hsh(k): return ((k*np.int64(-7046029254386353131))>>np.int64(13))&np.int64(0xFFFFFFFF)
hk=hsh(keys); np.bitwise_or.at(B,hk>>3,(1<<(hk&7)).astype(np.uint8)); del hk
print("фильтр",round(time.time()-T0),flush=True)
fs=sorted(glob.glob(os.path.join(D,"train","impressions","*.parquet")))
UID=[];TS=[]
for f in fs:
    tb=pq.read_table(f,columns=["user_id","timestamp"]); UID.append(tb.column("user_id").to_numpy()); TS.append(tb.column("timestamp").to_numpy())
nf=np.cumsum([0]+[len(u) for u in UID]); UID=np.concatenate(UID); TS=np.concatenate(TS)
o=np.lexsort((TS,UID)); last=np.zeros(len(UID),bool); e=np.r_[UID[o][1:]!=UID[o][:-1],True]; last[o[e]]=True; last|=(UID==0)
print("лент последних",last.sum(),round(time.time()-T0),flush=True)
N=111_400_000; cnt=np.zeros(N,np.int32); SK=[];ST=[]
for i,f in enumerate(fs):
    tb=pq.read_table(f,columns=["history__item_id"]); ho,h=lst(tb,"history__item_id")
    keep=np.repeat(last[nf[i]:nf[i+1]],np.diff(ho)); fid=np.repeat(np.arange(len(ho)-1),np.diff(ho))
    h=h[keep].astype(np.int64); fid=fid[keep]
    cnt+=np.bincount(h,minlength=N).astype(np.int32)
    for dd in range(1,9):
        ok=fid[dd:]==fid[:-dd]; a=h[:-dd][ok]; b=h[dd:][ok]   # a новее b
        for typ,(c,hh) in enumerate([(a,b),(b,a)]):          # typ0: кандидат новее события; typ1: кандидат старее
            k=(c<<SH)|hh; x=hsh(k); m=(B[x>>3]>>(x&7).astype(np.uint8))&1
            k=k[m.astype(bool)]
            if len(k):
                j=np.searchsorted(keys,k); j[j>=len(keys)]=0; g=keys[j]==k
                SK.append(j[g].astype(np.int32)); ST.append(np.full(g.sum(),typ*2+(dd>2),np.int8))
    if i%32==0: print(i,round(time.time()-T0),"совпадений",sum(map(len,SK)),flush=True)
SK=np.concatenate(SK);ST=np.concatenate(ST)
M=np.zeros((len(keys),4),np.int32); np.add.at(M,(SK,ST),1)
nz=M.sum(1)>0
np.savez(os.path.join(C,"h11_seq.npz"),keys=keys[nz],M=M[nz],cnt_items=np.flatnonzero(cnt),cnt_vals=cnt[cnt>0])
print("пар со связью",nz.sum(),"готово",round(time.time()-T0))
