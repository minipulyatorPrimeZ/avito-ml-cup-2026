from common import *
TB=np.array([1800,7200,21600,86400,259200,604800,2592000])
DB=np.array([-.01,-.001,-1e-5,0,1e-5,.001,.01])
SHAPE=(8,4,4,4,8)
def make():
    for p in ['features','nature','unique']: (W/p).mkdir(exist_ok=True)
    for bi in range(32):
        if (W/'nature'/f'{bi:02}.json').exists():continue
        df=read(W/'buckets'/f'{bi:02}.parquet').sort(['item_id','timestamp','split','feed_id'])
        it=df['item_id'].to_numpy();t=df['timestamp'].to_numpy().astype('int64');n=len(df)
        starts=np.r_[0,np.flatnonzero((it[1:]!=it[:-1])|(t[1:]!=t[:-1]))+1]
        ends=np.r_[starts[1:],n];sz=ends-starts;g=np.repeat(np.arange(len(starts)),sz)
        gi=it[starts];gt=t[starts];ng=len(starts)
        ist=np.r_[0,np.flatnonzero(it[1:]!=it[:-1])+1];ien=np.r_[ist[1:],n]
        itemn=np.repeat(ien-ist,ien-ist);itemfirst=np.repeat(ist,ien-ist);itemlast=np.repeat(ien-1,ien-ist)
        age=df['f4'].to_numpy();freqbin=np.searchsorted([2,5,20],itemn,side='right')
        agebin=np.searchsorted([.1,.3,.7],age,side='right')
        y=df['target'].to_numpy();tr=df['split'].to_numpy()==0
        keep=(df['role'].to_numpy()>0)|(df['split'].to_numpy()>0)
        selected=np.flatnonzero(keep)
        kept={c:df[c].to_numpy()[selected] for c in ['feed_id','item_id','user_id','timestamp','split','source_file','role','target']+F}
        kept['total_count']=itemn[selected].astype('float32')
        kept['seen_before']=(starts[g]-itemfirst)[selected].astype('float32')
        kept['seen_after']=(itemlast-ends[g]+1)[selected].astype('float32')
        kept['same_count']=sz[g][selected].astype('float32')
        span=np.maximum(t[itemlast]-t[itemfirst],1)
        kept['frequency_day']=(itemn*86400/span)[selected].astype('float32')
        # Encoded item/time keys permit window counts without crossing item boundaries.
        width=int(t.max()-t.min())+10_000_000
        keys=it.astype('int64')*width+(t-int(t.min()))
        for sec,name in [(1800,'30m'),(7200,'2h'),(86400,'day')]:
            lo=np.maximum(np.searchsorted(keys,keys-sec,side='left'),itemfirst)
            hi=np.minimum(np.searchsorted(keys,keys+sec,side='right'),itemlast+1)
            kept[f'n_prev_{name}']=(starts[g]-lo)[selected].astype('float32')
            kept[f'n_next_{name}']=(hi-ends[g])[selected].astype('float32')
        del keys,lo,hi,span,itemfirst,itemlast
        fmeans={};nature={'rows':n,'items':len(ist),'time_groups':ng,'ambiguous_time_groups':int((sz>1).sum()),'features':{}}
        u=df['user_id'].to_numpy();cross=(np.minimum.reduceat(np.where(u>0,u,2147483647),starts)<np.maximum.reduceat(u,starts))
        nature['cross_user_time_groups']=int(cross.sum())
        for f in F:
            v=df[f].to_numpy();m=np.add.reduceat(v.astype('float64'),starts)/sz;fmeans[f]=m
            un=np.unique(v);np.save(W/'unique'/f'{bi:02}_{f}.npy',un)
            spread=np.maximum.reduceat(v,starts)-np.minimum.reduceat(v,starts)
            itemspread=np.maximum.reduceat(v,ist)-np.minimum.reduceat(v,ist)
            multi=ien-ist>1
            near=(gi[1:]==gi[:-1])&(gt[1:]-gt[:-1]<1800)&(u[starts[1:]]!=u[starts[:-1]])&(u[starts[1:]]>0)&(u[starts[:-1]]>0)
            diff=m[1:]-m[:-1];valid=gi[1:]==gi[:-1];dt=gt[1:]-gt[:-1]
            curve=[]
            for b in range(8):
                ix=valid&(np.searchsorted(TB,dt)==b)
                curve.append(dict(bin=b,n=int(ix.sum()),up=int((diff[ix]>1e-7).sum()),down=int((diff[ix]<-1e-7).sum()),same=int((np.abs(diff[ix])<=1e-7).sum()),sum_abs=float(np.abs(diff[ix]).sum())))
            samp=np.arange(0,n,97);a=v[samp];af=age[samp];cnt=np.log1p(itemn[samp])
            # Sum sufficient statistics, allowing exact pooling of the fixed sample.
            corr={}
            for name,b in [('f4',af),('log_frequency',cnt)]:
                corr[name]=[len(a),float(a.sum(dtype='float64')),float(b.sum(dtype='float64')),float(np.square(a.astype('float64')).sum()),float(np.square(b.astype('float64')).sum()),float((a.astype('float64')*b).sum())]
            nature['features'][f]=dict(multi_items=int(multi.sum()),static_multi_items=int((itemspread[multi]<=1e-7).sum()),cross_time_equal=int((spread[cross]<=1e-7).sum()),near_cross_pairs=int(near.sum()),near_cross_equal=int((np.abs(diff[near])<=1e-7).sum()),curve=curve,corr=corr)
        statcounts=np.zeros((5,3)+SHAPE,dtype='int64');statpos=np.zeros_like(statcounts)
        # The delta bins distinguish exact zero from tiny but nonzero changes.
        signcounts=np.zeros((5,3,8,4,4,4,3,2),dtype='int64')
        for di,(direction,offset) in enumerate([('next',1),('prev',-1),('next2',2)]):
            j=np.arange(ng)+offset;jc=np.clip(j,0,ng-1)
            valid=(j>=0)&(j<ng)&(gi[jc]==gi)
            dt=np.abs(gt[jc]-gt).astype('float32');dt[~valid]=np.nan
            vr=valid[g];dr=dt[g]
            kept[f'dt_{direction}']=dr[selected]
            kept[f'has_{direction}']=vr[selected].astype('float32')
            if direction=='next2':kept['n_next2_between']=np.where(valid,sz[np.minimum(np.arange(ng)+1,ng-1)],0)[g][selected].astype('float32')
            timebin=np.searchsorted(TB,np.nan_to_num(dr,nan=1e12))
            take=np.flatnonzero(tr&vr)
            for fi,f in enumerate(F):
                cur=df[f].to_numpy();other=fmeans[f][jc][g]
                delta=(other-cur) if offset>0 else (cur-other)
                delta=delta.astype('float32');delta[~vr]=np.nan
                kept[f'd_{direction}_{f}']=delta[selected]
                kept[f'rate_{direction}_{f}']=(delta/np.maximum(dr/3600,.05))[selected]
                # Separate future innovation from a simple linear extrapolation of previous trend.
                if direction=='next':
                    prev=np.maximum(np.arange(ng)-1,0);pv=(np.arange(ng)>0)&(gi[prev]==gi)
                    pdt=np.maximum(gt-gt[prev],128)
                    pd=(cur-fmeans[f][prev][g]);pd[~pv[g]]=np.nan
                    kept[f'innovation_{f}']=(delta-pd*np.minimum(dr/pdt[g],10))[selected].astype('float32')
                level=np.searchsorted([.1,.3,.7],cur,side='right')
                dbin=np.searchsorted(DB,delta,side='right')
                idx=np.ravel_multi_index((timebin[take],level[take],agebin[take],freqbin[take],dbin[take]),SHAPE)
                statcounts[fi,di]=np.bincount(idx,minlength=np.prod(SHAPE)).reshape(SHAPE)
                statpos[fi,di]=np.bincount(idx,weights=y[take],minlength=np.prod(SHAPE)).astype('int64').reshape(SHAPE)
                sg=np.where(delta[take]>1e-7,2,np.where(delta[take]<-1e-7,0,1))
                ix=np.ravel_multi_index((timebin[take],level[take],agebin[take],freqbin[take],sg,y[take]),signcounts.shape[2:])
                signcounts[fi,di]=np.bincount(ix,minlength=np.prod(signcounts.shape[2:])).reshape(signcounts.shape[2:])
                del cur,other,delta,level,dbin,idx,sg,ix
        pl.DataFrame(kept).write_parquet(W/'features'/f'{bi:02}.parquet',compression='zstd')
        np.savez_compressed(W/'nature'/f'{bi:02}_trace.npz',count=statcounts,positive=statpos,sign=signcounts)
        dump(f'nature/{bi:02}.json',nature)
        log('BUCKET',bi,'rows',n,'groups',ng,'selected',len(selected))
        del df,kept,statcounts,statpos,signcounts,fmeans;gc.collect()
    aggregate()

def aggregate():
    parts=[json.loads((W/'nature'/f'{b:02}.json').read_text()) for b in range(32)]
    out={k:sum(p[k] for p in parts) for k in ['rows','items','time_groups','ambiguous_time_groups','cross_user_time_groups']};out['features']={}
    for f in F:
        pp=[p['features'][f] for p in parts]
        r={k:sum(p[k] for p in pp) for k in ['multi_items','static_multi_items','cross_time_equal','near_cross_pairs','near_cross_equal']}
        r['curve']=[{k:sum(p['curve'][b][k] for p in pp) for k in ['n','up','down','same','sum_abs']} for b in range(8)]
        for name in ['f4','log_frequency']:
            n,sx,sy,sxx,syy,sxy=np.sum([p['corr'][name] for p in pp],axis=0)
            r['corr_'+name]=float((sxy-sx*sy/n)/np.sqrt(max((sxx-sx*sx/n)*(syy-sy*sy/n),1e-30)))
        un=np.unique(np.concatenate([np.load(W/'unique'/f'{b:02}_{f}.npy') for b in range(32)]))
        positive=un[un>0];gap=np.diff(positive[:10000].astype('float64'))
        r.update(unique_values=len(un),minimum=float(un[0]),maximum=float(un[-1]),smallest_values=un[:100].tolist(),low_gaps_quantiles=np.quantile(gap,[0,.1,.5,.9,1]).tolist())
        out['features'][f]=r
        del un;gc.collect()
    dump('nature.json',out)
    counts=pos=sign=None
    for b in range(32):
        a=np.load(W/'nature'/f'{b:02}_trace.npz')
        if counts is None:counts=a['count'];pos=a['positive'];sign=a['sign']
        else:counts+=a['count'];pos+=a['positive'];sign+=a['sign']
    np.savez_compressed(W/'trace_cells.npz',count=counts,positive=pos,sign=sign,time_edges=TB,delta_edges=DB)
    trace=[]
    for fi,f in enumerate(F):
        for di,d in enumerate(['next','prev','next2']):
            for name,tb,ab,fb,lb in [('all',None,None,None,None),('under30m',[0],None,None,None),('under2h',[0,1],None,None,None),('30mto6h',[1,2],None,None,None),('new_low_rare_under2h',[0,1],[0],[0,1],[0]),('new_under2h',[0,1],[0],None,None),('rare_under2h',[0,1],None,[0,1],None),('low_under2h',[0,1],None,None,[0])]:
                cell=sign[fi,di]
                for ax,sel in enumerate([tb,lb,ab,fb]):
                    if sel is not None:cell=np.take(cell,sel,axis=ax)
                cell=cell.sum(axis=(0,1,2,3));nr=cell.sum(axis=1);pp=cell[:,1]
                rates=np.divide(pp,nr,out=np.zeros(3),where=nr>0);base=pp.sum()/max(nr.sum(),1)
                trace.append(dict(feature=f,direction=d,segment=name,n=int(nr.sum()),p=base,sign_n=nr.tolist(),sign_p=rates.tolist(),up_lift=float(rates[2]/max(base,1e-30)),up_vs_zero=float(rates[2]/max(rates[1],1e-30))))
    dump('trace_summary.json',trace);log('AGGREGATED')
if __name__=='__main__':make()
