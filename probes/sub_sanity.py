"""23.11: дешёвые проверки сабмита: ничьи в ленте (метрика пессимистична к ничьим), дубликаты ключей, совпадение с sample_submission."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

S = r"D:\avitoTech\competition\competition\sample_submission.parquet"
ss = pq.read_table(S).to_pandas()
print("sample_submission:", len(ss), "строк, колонки", list(ss.columns))
print("дубликаты (feed_id, item_id) в sample:", int(ss.duplicated(["feed_id", "item_id"]).sum()))
for name in [r"D:\avitoTech\competition\runs\eq_L8b\submission.parquet", r"D:\avitoTech\competition\runs\nn_pair12_lead_e16_s64\submission.parquet",
             r"D:\avitoTech\competition\runs\nn_cv_lead_all_s62\submission.parquet"]:
    t = pq.read_table(name).to_pandas()
    m = ss[["feed_id", "item_id"]].merge(t, on=["feed_id", "item_id"], how="left")
    print(name.split("\\")[-2], "строк", len(t), "| нет в сабмите:", int(m.score.isna().sum()), "| дубликаты ключей:", int(t.duplicated(["feed_id", "item_id"]).sum()))
    g = t.groupby("feed_id")["score"]
    n = g.size()
    nu = g.nunique()
    tied_feeds = (nu < n).mean()
    tied_rows = 1 - nu.sum() / n.sum()
    print(f"   ленты с ничьими {tied_feeds:.4f}; доля строк-ничьих {tied_rows:.5f}; dtype {t.score.dtype}")
# ничьи в самих данных test: одинаковый item_id дважды в ленте?
import glob
fs = sorted(glob.glob(r"D:\avitoTech\competition\competition\test\impressions\*.parquet"))
dup = 0; tot = 0
for f in fs:
    tt = pq.read_table(f, columns=["feed_id", "item_id"]).to_pandas()
    for ids in tt.item_id:
        tot += 1
        dup += len(ids) != len(set(ids))
print("ленты test с повтором item_id:", dup, "из", tot)
