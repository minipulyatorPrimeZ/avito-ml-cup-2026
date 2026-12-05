from common import *
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

def localize(d):
    return d.with_columns((pl.col('n_prev_day')+pl.col('n_next_day')+pl.col('same_count')).cast(pl.Float32).alias('total_count'),pl.col('n_prev_day').alias('seen_before'),pl.col('n_next_day').alias('seen_after')).with_columns((pl.col('total_count')/2).alias('frequency_day'))
def model_features(d):
    excluded=['feed_id','item_id','user_id','timestamp','split','source_file','role','target','profile','synthetic_horizon']
    full=[c for c in d.columns if c not in excluded]
    control=[c for c in full if not (c.startswith(('d_next_','d_next2_','rate_next_','rate_next2_','innovation_')))]
    assert not set(excluded)&set(full)
    return full,control

def fit(x,y,feat,tr,va,name,rounds=800,stop=True):
    dst=W/'models'/f'{name}.txt'
    if dst.exists():return lgb.Booster(model_file=str(dst))
    params=dict(objective='binary',metric='binary_logloss',learning_rate=.04,num_leaves=31,min_data_in_leaf=300,feature_fraction=.9,bagging_fraction=.8,bagging_freq=1,lambda_l2=10,seed=72,num_threads=4,verbosity=-1,force_col_wise=True,deterministic=True)
    ds=lgb.Dataset(x[tr],label=y[tr],feature_name=feat,free_raw_data=True)
    cb=[lgb.log_evaluation(200)];valid=None
    if stop:
        valid=[lgb.Dataset(x[va],label=y[va],reference=ds)];cb.append(lgb.early_stopping(80,verbose=False))
    m=lgb.train(params,ds,num_boost_round=rounds,valid_sets=valid,callbacks=cb);m.save_model(str(dst));log('MODEL',name,m.current_iteration(),m.best_iteration)
    return m

def auc_within(f,y,p):
    d=pl.DataFrame(dict(f=f,y=y,p=p)).with_columns(pl.col('p').rank('average').over('f').alias('rk'))
    g=d.group_by('f').agg(pl.len().alias('n'),pl.col('y').sum().alias('pos'),(pl.col('rk')*pl.col('y')).sum().alias('r'))
    g=g.filter((pl.col('pos')>0)&(pl.col('pos')<pl.col('n')))
    if not len(g):return None
    return float(g.select((pl.col('r')-pl.col('pos')*(pl.col('pos')+1)/2)/(pl.col('pos')*(pl.col('n')-pl.col('pos')))).to_series().mean())

def scores(d,p):
    f=d['feed_id'].to_numpy();y=d['target'].to_numpy()
    return dict(rows=len(d),feeds=d['feed_id'].n_unique(),positive_rate=float(y.mean()),auc=float(roc_auc_score(y,p)),within_feed_auc=auc_within(f,y,p),ndcg=float(metric(f,y,p)[1].mean()),logloss=float(log_loss(y,p)))

def preflight():
    man=read(W/'feed_manifest.parquet').filter(pl.col('split')==1).sort('feed_id');rel=read(W/'inputs/release_manifest.parquet').sort('feed_id');mask=read(W/'inputs/lastval_mask.parquet').sort('feed_id')
    assert man['feed_id'].equals(rel['feed_id']) and man['user_id'].equals(rel['user_id']) and man['timestamp'].equals(rel['timestamp'])
    assert mask['feed_id'].equals(rel['feed_id']) and mask['es_release'].equals(rel['es_release'])
    base=read(W/'inputs/val_scores.parquet').sort(KEY);joined=base.join(rel.select('feed_id','es_release'),on='feed_id',how='left')
    assert joined['_es'].equals(joined['es_release'])
    for c in ['inner_es_0','inner_es_1','inner_es_2','inner_es_3','inner_es_4']:
        assert rel.group_by('group_key').agg(pl.col(c).n_unique())[c].max()==1
    assert rel.group_by('group_key').agg(pl.col('fold').n_unique())['fold'].max()==1
    dump('mask_preflight.json',dict(mismatches=0,uses_exact_release_masks=True,recomputes_polars_hash=False,mask_sha256=sha(W/'inputs/lastval_mask.parquet'),release_sha256=sha(W/'inputs/release_manifest.parquet'),base_sha256=sha(W/'inputs/val_scores.parquet')))

def main():
    preflight();(W/'models').mkdir(exist_ok=True)
    d=pl.concat([read(p) for p in sorted((W/'sparse').glob('*.parquet'))]).sort(KEY);d=localize(d)
    full,control=model_features(d);dump('channel_features.json',dict(full=full,control=control,future=[c for c in full if c not in control]))
    t=d['timestamp'].to_numpy();y=d['target'].to_numpy();r=d['role'].to_numpy();g=groupkey(d['feed_id'].to_numpy(),d['user_id'].to_numpy());h=userhash(g)
    feeds=d.select('feed_id','timestamp').unique();timecut=float(np.quantile(feeds['timestamp'].to_numpy(),.8))
    early=t<timecut;tune=(h//10%2==0)
    fitmask=(r==1)&early;stop=(r==2)&tune&early
    audits=dict(user=(r==2)&~tune&early,time=(r==1)&~early,user_time=(r==2)&~tune&~early)
    report=dict(timecut=timecut,source_files=d['source_file'].n_unique(),train_rows=int(fitmask.sum()),stopping_rows=int(stop.sum()),audits={k:int(v.sum()) for k,v in audits.items()},models={},single_raw={})
    assert d['source_file'].n_unique()>=64
    for f in F:
        report['single_raw'][f]={}
        for direction in ['next','prev','next2']:
            col=f'd_{direction}_{f}';m=audits['user_time']&np.isfinite(d[col].to_numpy());dd=d.filter(pl.Series(m));pp=dd[col].to_numpy()
            if len(dd):report['single_raw'][f][direction]=scores(dd,1/(1+np.exp(-pp)))
    predtable=d.select(KEY+['target','timestamp','user_id','role','profile','has_next','f4','total_count'])
    saved={}
    for name,feats in [('control',control),('full',full)]+[(f'only_{f}',control+[c for c in full if c not in control and c.endswith('_'+f)]) for f in F]:
        x=d.select(feats).to_numpy().astype('float32');m=fit(x,y,feats,fitmask,stop,'audit_'+name)
        pp=m.predict(x,num_threads=4);predtable=predtable.with_columns(pl.Series(name,pp))
        report['models'][name]={scope:scores(d.filter(pl.Series(ix)),pp[ix]) for scope,ix in audits.items()}
        report['models'][name]['iterations']=m.current_iteration();dump('train_audit.json',report)
        if name in ['control','full']:
            final=fit(x,y,feats,r==1,None,'final_'+name,rounds=m.current_iteration(),stop=False);saved[name]=final
        del x,m,pp;gc.collect()
    predtable.write_parquet(W/'train_audit_predictions.parquet')
    del d,predtable;gc.collect()
    for split,sid in [('val',1),('test',2)]:
        outs=[]
        for p in sorted((W/'features').glob('*.parquet')):
            d=localize(read(p).filter(pl.col('split')==sid))
            out=d.select(KEY+['user_id','timestamp','target','has_next','has_prev','has_next2','dt_next','f4','f5','total_count','same_count','n_next_2h','d_next_f5','d_prev_f5','d_next_f3','d_next_f2'])
            preds={}
            for name,feats in [('control',control),('full',full)]:
                preds[name]=saved[name].predict(d.select(feats).to_numpy().astype('float32'),num_threads=4)
                out=out.with_columns(pl.Series(name,preds[name]))
            eps=1e-7
            logit=lambda a:np.log(np.clip(a,eps,1-eps)/(1-np.clip(a,eps,1-eps)))
            out=out.with_columns(pl.Series('future_residual',logit(preds['full'])-logit(preds['control'])))
            outs.append(out)
        pl.concat(outs).sort(KEY).write_parquet(W/f'{split}_channel.parquet',compression='zstd');log('PREDICTED',split)
    dump('channel_provenance.json',dict(labels='train only',val_labels_used=False,item_id_in_features=False,protocol_sha256=sha(W/'PROTOCOL.json'),models={n:sha(W/'models'/f'final_{n}.txt') for n in saved},features_sha256=sha(W/'channel_features.json')))
if __name__=='__main__':main()
