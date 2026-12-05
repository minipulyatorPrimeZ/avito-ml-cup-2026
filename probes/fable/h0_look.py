import pyarrow.parquet as pq, numpy as np, glob, os, sys
D=r"D:\avitoTech\competition\competition"
for sp in ["train","val","test"]:
    fs=sorted(glob.glob(os.path.join(D,sp,"impressions","*.parquet")))
    pf=pq.ParquetFile(fs[0])
    print(sp,len(fs),os.path.basename(fs[0]),pf.metadata.num_rows,pf.metadata.num_row_groups)
    if sp!="train": print(pf.schema_arrow)
    t=pf.read_row_group(0).slice(0,3).to_pylist()
    for r in t[:2]:
        print({k:(v[:12] if isinstance(v,list) else v) for k,v in r.items() if k!="user_embedding"})
    tb=pf.read(columns=["feed_id","timestamp","user_id"]).to_pandas()
    print(tb.head(8).to_string())
    print("feed_id sorted?",tb.feed_id.is_monotonic_increasing,"ts sorted?",tb.timestamp.is_monotonic_increasing, "uid0 share",(tb.user_id==0).mean())
