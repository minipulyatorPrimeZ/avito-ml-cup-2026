import sys, numpy as np, pyarrow.parquet as pq, pandas as pd
sys.path.insert(0, "D:/avitoTech/competition")
from common import ndcg
R = "D:/avitoTech/competition/runs/"
names = sys.argv[1].split(",")
Z = None
for n in names:
    t = pq.read_table(R + n + "/val_pred.parquet", columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    g = t.groupby("feed_id")["score"]
    z = ((t.score - g.transform("mean")) / (g.transform("std") + 1e-9)).values
    print(f"{n:28s} {ndcg(t.feed_id.values, t.score.values, t.target.values):.5f}")
    Z = z if Z is None else Z + z
print(f"ПУЛ из {len(names)}: {ndcg(t.feed_id.values, Z, t.target.values):.5f}")
