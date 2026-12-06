import sys, pyarrow.parquet as pq, numpy as np
s = pq.read_table("D:/avitoTech/sample_submission.parquet", columns=["feed_id","item_id"]).to_pandas()
ref = pq.read_table("D:/avitoTech/competition/runs/far_hz_e6/submission.parquet").to_pandas()
for p in sys.argv[1:]:
    a = pq.read_table(p).to_pandas()
    ok = len(a) == len(s) and set(zip(a.feed_id, a.item_id)) == set(zip(s.feed_id, s.item_id)) and a.score.notna().all()
    m = a.merge(ref, on=["feed_id","item_id"])
    print(p, "format ok" if ok else "BAD", "corr with far_hz_e6 %.4f" % np.corrcoef(m.score_x, m.score_y)[0,1])
