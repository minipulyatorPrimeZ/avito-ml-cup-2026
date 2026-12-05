# момент снимка истории: в паре лент A->B клики A должны быть в H(B) НОВЕЕ всего H(A)
import os
import pyarrow.parquet as pq, numpy as np, glob, time, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
D=r"D:\avitoTech\competition\competition"
fs=sorted(glob.glob(os.path.join(D,"train","impressions","*.parquet")))[::4]   # 128 файлов
T0=time.time()
def lst(tb,c):
    col=tb.column(c).combine_chunks(); return col.offsets.to_numpy(), col.values.to_numpy()
UID=[];TS=[];H={};CL={}
rows=[]
for i,f in enumerate(fs):
    tb=pq.read_table(f,columns=["user_id","timestamp","item_id","target","history__item_id"])
    u=tb.column("user_id").to_numpy(); t=tb.column("timestamp").to_numpy()
    o,it=lst(tb,"item_id"); _,y=lst(tb,"target"); ho,h=lst(tb,"history__item_id")
    rows.append((u,t,o,it,y,ho,h))
    UID.append(u);TS.append(t)
nf=np.cumsum([0]+[len(u) for u in UID]); U=np.concatenate(UID); T=np.concatenate(TS).astype(np.int64)
o=np.lexsort((T,U)); ok=(U[o][1:]==U[o][:-1])&(T[o][1:]>T[o][:-1])&(U[o][1:]!=0)
A=o[:-1][ok]; B=o[1:][ok]; print("пар A->B",len(A),round(time.time()-T0),flush=True)
def get(g):
    fi=np.searchsorted(nf,g,"right")-1; r=g-nf[fi]; u,t,oo,it,y,ho,h=rows[fi]
    return it[oo[r]:oo[r+1]],y[oo[r]:oo[r+1]],h[ho[r]:ho[r+1]]
res=[];dts=[]
for a,b in zip(A,B):
    ita,ya,ha=get(a); itb,yb,hb=get(b)
    cl=ita[ya>0]
    if len(ha)<4 or len(cl)==0: continue
    w=np.flatnonzero(hb[:len(hb)-3]==ha[0]); m=-1
    for i0 in w:
        if hb[i0+1]==ha[1] and hb[i0+2]==ha[2] and hb[i0+3]==ha[3]: m=i0;break
    if m<0: continue
    for c in cl:
        j=np.flatnonzero(hb==c)
        res.append((m, j.min() if len(j) else -1, j.max() if len(j) else -1, len(cl))); dts.append(T[b]-T[a])
r=np.array(res); dts=np.array(dts)/3600
print("кликов A с найденным стыком:",len(r)," клик найден в H(B):",(r[:,1]>=0).mean())
f=r[r[:,1]>=0]
print("клик новее всего H(A) (j < m):",(f[:,2]<f[:,0]).mean(),"; клик ВНУТРИ старой части (j_min >= m):",(f[:,1]>=f[:,0]).mean())
# сколько событий между началом H(A) и кликом, по dt
for lo,hi in [(0,1),(1,6),(6,24),(24,1e9)]:
    s=(dts>=lo)&(dts<hi)&(r[:,1]>=0)&(r[:,2]<r[:,0])
    if s.sum(): print(" dt %g-%g ч: пар %d, медиана m %.0f, медиана (m-1-j_max) событий между кликом и H(A) %.0f; доля, где клик сразу над H(A) (нет событий между): %.3f"%(lo,hi,s.sum(),np.median(r[s,0]),np.median(r[s,0]-1-r[s,2]),((r[s,0]-1-r[s,2])==0).mean()))
