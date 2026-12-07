import pyarrow.parquet as pq, numpy as np
a = pq.read_table("D:/avitoTech/merge/submission_ab50_qwinpop.parquet").to_pandas()
b = pq.read_table("D:/avitoTech/merge/submission_ab50_qwin.parquet").to_pandas()
s = pq.read_table("D:/avitoTech/sample_submission.parquet", columns=["feed_id","item_id"]).to_pandas()
print(len(a), len(s), a.score.isna().sum(), a.columns.tolist(), a.dtypes.tolist())
print("keys match sample:", set(zip(a.feed_id, a.item_id)) == set(zip(s.feed_id, s.item_id)))
def top(d):
    d = d.sort_values(["feed_id","score"], ascending=[True,False]); return d.groupby("feed_id").item_id.first()
ta, tb = top(a), top(b)
print("feeds", len(ta), "first place differs:", round((ta != tb.loc[ta.index]).mean(), 4))
m = a.merge(b, on=["feed_id","item_id"]); print("corr", np.corrcoef(m.score_x, m.score_y)[0,1])
