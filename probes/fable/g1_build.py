# кэш OOF-судьи: 32 файла train (исключённые), все строки: метки, день, q, признаки lead_rnd, z-score 24 сетей
import glob, os, sys, numpy as np, pyarrow.parquet as pq, time
R=r"D:\avitoTech\competition\runs"; TR=r"D:\avitoTech\competition\competition\train\impressions"
LD=r"D:\avitoTech\feats\lead_rnd\train"; OUT=r"D:\avitoTech\tmp\fable\cache\g"
nets=sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(R+r"\*\oof_train\\"))
nets=[n for n in nets if not n.startswith("near_w2")]
import pyarrow.parquet as _pq
_n0=_pq.read_metadata(os.path.join(R,"nn_pair12_lead_s49","oof_train",sorted(os.listdir(os.path.join(R,"nn_pair12_lead_s49","oof_train")))[0])).num_rows
nets=[n for n in nets if len(glob.glob(os.path.join(R,n,"oof_train","*.parquet")))==32 and _pq.read_metadata(sorted(glob.glob(os.path.join(R,n,"oof_train","*.parquet")))[0]).num_rows==_n0]
nets=[n for n in nets if n not in ("nn_aux_e8b","nn_oof")]
print(nets,flush=True)
files=sorted(os.path.basename(p) for p in glob.glob(os.path.join(R,"nn_pair12_lead_s49","oof_train","*.parquet")))
zq=np.load(r"D:\avitoTech\feats\rnd.npz"); o=np.argsort(zq["feed_id"]); qf=zq["feed_id"][o]; qq=zq["q"][o]
cols={k:[] for k in ["feed","item","y","ts","user","pos","f5","q","dt1","d51","n","d5l","fidx"]}; Z=[]
t0=time.time()
for fi,fn in enumerate(files):
    t=pq.read_table(os.path.join(TR,fn),columns=["feed_id","timestamp","user_id","item_id","target","pos","f5"])
    it=t.column("item_id").combine_chunks(); ln=np.diff(it.offsets.to_numpy()); nr=int(ln.sum())
    feed=np.repeat(t.column("feed_id").to_numpy(),ln); item=it.flatten().to_numpy()
    cols["feed"].append(feed.astype(np.int64)); cols["item"].append(item.astype(np.int64))
    cols["y"].append((t.column("target").combine_chunks().flatten().to_numpy()>0).astype(np.int8))
    cols["ts"].append(np.repeat(t.column("timestamp").to_numpy().astype(np.int64),ln))
    cols["user"].append(np.repeat(t.column("user_id").to_numpy().astype(np.int64),ln))
    cols["pos"].append(t.column("pos").combine_chunks().flatten().to_numpy().astype(np.int16))
    cols["f5"].append(t.column("f5").combine_chunks().flatten().to_numpy().astype(np.float32))
    j=np.searchsorted(qf,feed); j=np.minimum(j,len(qf)-1); cols["q"].append(np.where(qf[j]==feed,qq[j],0).astype(np.float32))
    z=np.load(os.path.join(LD,fn+".npz")); assert int(z["nrows"][0])==nr
    dt1=np.full(nr,np.inf,np.float32); dt1[z["idx"]]=z["dt1"]; d51=np.zeros(nr,np.float32); d51[z["idx"]]=z["d51"]
    n=np.zeros((nr,5),np.float32); n[z["idx"]]=z["n"]; d5l=np.zeros((nr,5),np.float32); d5l[z["idx"]]=z["d5l"]
    cols["dt1"].append(dt1); cols["d51"].append(d51); cols["n"].append(n); cols["d5l"].append(d5l); cols["fidx"].append(np.full(nr,fi,np.int8))
    zz=np.zeros((nr,len(nets)),np.float32)
    start=np.r_[0,np.cumsum(ln)[:-1]]; gid=np.repeat(np.arange(len(ln)),ln)
    oraw=np.argsort(feed,kind='stable')
    for k,nm in enumerate(nets):
        o_=pq.read_table(os.path.join(R,nm,"oof_train",fn),columns=["feed_id","item_id","score"])
        fo=o_.column("feed_id").to_numpy(); oo=np.argsort(fo,kind="stable")
        assert o_.num_rows==nr and (fo[oo]==feed[oraw]).all() and (o_.column("item_id").to_numpy()[oo]==item[oraw]).all(), (nm,fn)
        s=np.empty(nr,np.float64); s[oraw]=o_.column("score").to_numpy().astype(np.float64)[oo]
        m=np.bincount(gid,s)/ln; v=np.bincount(gid,(s-m[gid])**2)/ln
        zz[:,k]=(s-m[gid])/(np.sqrt(v[gid])+1e-9)
    Z.append(zz); print(fi,fn[:10],nr,f"{time.time()-t0:.0f}s",flush=True)
np.savez(os.path.join(OUT,"oof_rows.npz"),nets=np.array(nets),**{k:np.concatenate(v) for k,v in cols.items()})
np.save(os.path.join(OUT,"oof_z.npy"),np.concatenate(Z))
print("done",nets)
