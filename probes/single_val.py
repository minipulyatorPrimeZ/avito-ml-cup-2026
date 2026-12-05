import sys
import pyarrow.parquet as pq
sys.path.insert(0, "D:/avitoTech/competition")
from common import ndcg
for m in ["nn_pair12_lead_e16_s64", "nn_pair12_lead_e16_s69", "nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_all_s61", "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]:
    t = pq.read_table(f"D:/avitoTech/competition/runs/{m}/val_pred.parquet", columns=["feed_id", "target", "score"])
    print(m, round(ndcg(t.column("feed_id").to_numpy(), t.column("score").to_numpy(), t.column("target").to_numpy()), 5))
