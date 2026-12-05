import pyarrow.parquet as pq, numpy as np, glob, os, pandas as pd
D=r"D:\avitoTech\competition\competition"
fs=sorted(glob.glob(os.path.join(D,"val","impressions","*.parquet")))
df=pq.read_table(fs[3],columns=["feed_id","user_id","item_id","category_id","f1","f2","f3","f4","f5","target"]).to_pandas()
for k in [0,1,2,3,4,5]:
    r=df.iloc[k]; d=pd.DataFrame({c:r[c] for c in ["item_id","category_id","f1","f2","f3","f4","f5","target"]})
    g=d.groupby("f2").agg(n=("item_id","size"),cats=("category_id",lambda x:sorted(set(x))[:8]),clicks=("target","sum"),f1m=("f1","mean"),f4m=("f4","mean"),f5m=("f5","mean")).sort_values("n",ascending=False)
    print("feed",r.feed_id,"N",len(d)); print(g.head(9).round(3).to_string())
