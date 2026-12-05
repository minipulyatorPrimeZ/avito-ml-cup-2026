"""Independent sparse observation stream, label-free density and finite horizons."""
from common import *

def settings():
    m=read(W/'feed_manifest.parquet');end=int(m.filter(pl.col('split')==0)['timestamp'].max())
    ex=json.loads((W/'extraction.json').read_text()); train=m.filter(pl.col('split')==0)
    trainrate=ex['rows']['train']/(int(train['timestamp'].max())-int(train['timestamp'].min()))
    profiles=[]
    for name,qs,ss in [('val',1,[1,2]),('test',2,[2])]:
        obs=m.filter(pl.col('split').is_in(ss));query=m.filter(pl.col('split')==qs)
        if qs==1:
            lastmask=read(W/'inputs/lastval_mask.parquet').filter(pl.col('is_lastval')).select('feed_id')
            query=query.join(lastmask,on='feed_id',how='inner')
        else:
            query=query.with_columns(pl.Series('group_key',groupkey(query['feed_id'].to_numpy(),query['user_id'].to_numpy())))
            query=query.sort(['group_key','timestamp','feed_id']).unique(subset='group_key',keep='last')
        finish=int(obs['timestamp'].max());begin=int(obs['timestamp'].min())
        horizons=np.sort(finish-query['timestamp'].to_numpy().astype('int64'))
        q=sum(ex['rows'][['train','val','test'][s]] for s in ss)/(finish-begin)/trainrate
        profiles.append(dict(name=name,q=float(min(q,1)),horizons=horizons))
    cutoff=end-max(int(p['horizons'].max()) for p in profiles)
    dump('sparse_settings.json',dict(query_cutoff=cutoff,train_end=end,profiles=[dict(name=p['name'],query_scope='last_feed_per_user',keep_probability=p['q'],horizon_quantiles=np.quantile(p['horizons'],[0,.1,.5,.9,1]).tolist()) for p in profiles],frequency_definition='local prev1day + next1day + same-time; global historical item counts excluded from model',not_matched='Item popularity distribution, production versus random exposure and exact hourly/weekend mix are not made equal by marginal intensity matching.'))
    return profiles,cutoff

def make():
    profiles,cutoff=settings();(W/'sparse').mkdir(exist_ok=True)
    for bi in range(32):
        dst=W/'sparse'/f'{bi:02}.parquet'
        if dst.exists():continue
        df=read(W/'buckets'/f'{bi:02}.parquet').filter(pl.col('split')==0).sort(['item_id','timestamp','feed_id'])
        it=df['item_id'].to_numpy().astype('int64');t=df['timestamp'].to_numpy().astype('int64');feed=df['feed_id'].to_numpy();role=df['role'].to_numpy()
        fh=userhash(feed.astype('uint64')+np.uint64(720000001));qh=userhash(feed.astype('uint64')+np.uint64(720000003))
        width=int(t.max()-t.min())+20_000_000;origin=int(t.min());keys=it*width+(t-origin)
        outputs=[]
        for pi,pr in enumerate(profiles):
            query=np.flatnonzero((role>0)&(t<=cutoff)&(qh%2==pi))
            if not len(query):continue
            obs=np.flatnonzero(fh.astype('float64')/float(2**64)<pr['q'])
            st=np.r_[0,np.flatnonzero(keys[obs][1:]!=keys[obs][:-1])+1];en=np.r_[st[1:],len(obs)];ns=en-st
            ix=obs[st];gi=it[ix];gt=t[ix];gkey=keys[ix];pref=np.r_[0,np.cumsum(ns)]
            qkey=keys[query];qt=t[query];qi=it[query]
            left=np.searchsorted(gkey,qkey,'left');right=np.searchsorted(gkey,qkey,'right')
            horizon=pr['horizons'][(qh[query]//2%len(pr['horizons'])).astype('int64')]
            endpoint=qt+horizon
            kept={c:df[c].to_numpy()[query] for c in ['feed_id','item_id','user_id','timestamp','split','source_file','role','target']+F}
            kept['profile']=np.full(len(query),pi,dtype='uint8');kept['synthetic_horizon']=horizon.astype('float32')
            retained=fh[query].astype('float64')/float(2**64)<pr['q']
            same=(pref[right]-pref[left])+1-retained.astype('int64');kept['same_count']=same.astype('float32')
            for sec,name in [(1800,'30m'),(7200,'2h'),(86400,'day')]:
                lo=np.searchsorted(gkey,qkey-sec,'left');hi=np.searchsorted(gkey,qi*width+np.minimum(qt+sec,endpoint)-origin,'right')
                # Wide item encoding prevents crossing item boundaries for these windows.
                kept[f'n_prev_{name}']=(pref[left]-pref[lo]).astype('float32');kept[f'n_next_{name}']=(pref[hi]-pref[right]).astype('float32')
            kept['seen_before']=kept['n_prev_day'];kept['seen_after']=kept['n_next_day']
            kept['total_count']=kept['seen_before']+kept['seen_after']+same;kept['frequency_day']=kept['total_count']/2
            fm={f:np.add.reduceat(df[f].to_numpy()[obs].astype('float64'),st)/ns for f in F}
            pv=np.clip(left-1,0,len(st)-1);pvalid=(left>0)&(gi[pv]==qi)
            pdt=np.maximum(qt-gt[pv],128)
            for direction,idx in [('next',right),('prev',left-1),('next2',right+1)]:
                jc=np.clip(idx,0,len(st)-1);valid=(idx>=0)&(idx<len(st))&(gi[jc]==qi)
                if direction!='prev':valid&=gt[jc]<=endpoint
                dt=np.abs(gt[jc]-qt).astype('float32');dt[~valid]=np.nan
                kept[f'dt_{direction}']=dt;kept[f'has_{direction}']=valid.astype('float32')
                if direction=='next2':
                    prevnext=np.clip(right,0,len(st)-1);kept['n_next2_between']=np.where(valid,ns[prevnext],0).astype('float32')
                for f in F:
                    cur=kept[f];delta=((cur-fm[f][jc]) if direction=='prev' else (fm[f][jc]-cur)).astype('float32');delta[~valid]=np.nan
                    kept[f'd_{direction}_{f}']=delta;kept[f'rate_{direction}_{f}']=delta/np.maximum(dt/3600,.05)
                    if direction=='next':
                        pd=cur-fm[f][pv];pd[~pvalid]=np.nan
                        kept[f'innovation_{f}']=(delta-pd*np.minimum(dt/pdt,10)).astype('float32')
            outputs.append(pl.DataFrame(kept))
        out=pl.concat(outputs);out.write_parquet(dst,compression='zstd');log('SPARSE',bi,len(out))
        del df,outputs,out;gc.collect()
    log('SPARSE COMPLETE')
if __name__=='__main__':make()
