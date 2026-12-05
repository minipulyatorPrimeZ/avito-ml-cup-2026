import numpy as np, pyarrow.parquet as pq, pandas as pd
base = r"D:/avitoTech/competition/"
def load(n):
    t = pq.read_table(base + n).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    return t
L = load("runs/eq_L8b/submission.parquet")
for n in ["submission_eq_L8b_tv.parquet", "submission_eq_L8b_ft0.parquet"]:
    s = load(n)
    assert len(s) == len(L) and np.array_equal(s.item_id.values, L.item_id.values) and np.array_equal(s.feed_id.values, L.feed_id.values)
    print(n, "rows", len(s), "feeds", s.feed_id.nunique(), "nan", int(s.score.isna().sum()))
    df = pd.DataFrame({"f": s.feed_id.values, "a": s.score.values, "b": L.score.values})
    r = df.groupby("f")[["a", "b"]].rank()
    df["ra"], df["rb"] = r.a, r.b
    c = df.groupby("f").apply(lambda g: np.corrcoef(g.ra, g.rb)[0, 1] if len(g) > 2 else np.nan)
    print("   Спирмен в ленте с eq_L8b: среднее %.4f, медиана %.4f" % (c.mean(), c.median()))
