from common import *
def main():
    out=W/'buckets';out.mkdir(exist_ok=True)
    if (W/'extraction.json').exists():log('already extracted');return
    files={s:sorted((D/s/'impressions').glob('*.parquet')) for s in ['train','val','test']}
    chosen=sorted(np.random.default_rng(72).choice(512,64,replace=False).tolist())
    dump('selected_train_files.json',dict(indices=chosen,files=[str(files['train'][j]) for j in chosen]))
    writers={};man=[];nr={}
    for sid,(s,ff) in enumerate(files.items()):
        nr[s]=0
        for j,p in enumerate(ff):
            cols=['feed_id','timestamp','user_id','item_id']+F+(['target'] if s!='test' else [])
            df=read(p,columns=cols)
            g=groupkey(df['feed_id'].to_numpy(),df['user_id'].to_numpy());h=userhash(g)
            role=np.zeros(len(df),dtype=np.uint8)
            if s=='train' and j in chosen:role=np.where(h%10==0,2,np.where(h%8==0,1,0)).astype('uint8')
            df=df.with_columns(pl.lit(sid,dtype=pl.UInt8).alias('split'),pl.lit(j,dtype=pl.Int16).alias('source_file'),pl.Series('role',role))
            man.append(df.select('feed_id','timestamp','user_id','split','source_file','role'))
            df=df.explode(['item_id']+F+(['target'] if s!='test' else []))
            if s=='test':df=df.with_columns(pl.lit(-1,dtype=pl.Int8).alias('target'))
            df=df.with_columns((pl.col('item_id')%32).cast(pl.UInt8).alias('bucket')).select(['feed_id','timestamp','user_id','split','source_file','role','target','item_id']+F+['bucket'])
            for key,part in df.partition_by('bucket',as_dict=True).items():
                b=key[0];table=part.drop('bucket').to_arrow()
                if b not in writers:writers[b]=pq.ParquetWriter(out/f'{b:02}.parquet',table.schema,compression='zstd',compression_level=2)
                writers[b].write_table(table)
            nr[s]+=len(df)
            if j%32==0:log(s,j,len(df),'total',nr[s])
            del df;gc.collect()
    for wr in writers.values():wr.close()
    m=pl.concat(man);m.write_parquet(W/'feed_manifest.parquet')
    dump('extraction.json',dict(rows=nr,feeds=m.group_by('split').len().to_dicts(),sources={s:len(f) for s,f in files.items()},protocol_sha256=sha(W/'PROTOCOL.json')))
    log('EXTRACTED',nr)
if __name__=='__main__':main()
