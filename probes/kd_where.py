"""04.12: where do the KD students (eq_kd7) differ from their teacher pool (eq_hz7) on test?
Split rows by: channel coverage (future show of the item within 96 h in the test stream, lead_rnd/test), day, item coldness.
Descriptive only (no labels on test)."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"D:\avitoTech\competition\runs"
TEST = r"D:\avitoTech\competition\competition\test\impressions"
LEAD = r"D:\avitoTech\feats\lead_rnd\test"
A, B = sys.argv[1], sys.argv[2]


def zload(run):
    t = pq.read_table(os.path.join(R, run, "submission.parquet")).to_pandas()
    g = t.groupby("feed_id")["score"]
    t["z"] = (t["score"] - g.transform("mean")) / (g.transform("std", ddof=0) + 1e-9)
    return t[["feed_id", "item_id", "z"]]


rows = []
files = sorted(glob.glob(os.path.join(TEST, "*.parquet")))
for fp in files:
    t = pq.read_table(fp, columns=["feed_id", "timestamp", "item_id"]).to_pandas()
    n = t["item_id"].map(len).to_numpy()
    fid = np.repeat(t["feed_id"].to_numpy(), n)
    ts = np.repeat(t["timestamp"].to_numpy(), n)
    it = np.concatenate(t["item_id"].to_numpy()).astype(np.int64)
    fut = np.zeros(len(it), bool)
    lp = os.path.join(LEAD, os.path.basename(fp) + ".npz")
    if os.path.exists(lp):
        z = np.load(lp)
        assert int(z["nrows"][0]) == len(it), (fp, z["nrows"], len(it))
        fut[z["idx"]] = True
    rows.append(pd.DataFrame({"feed_id": fid, "item_id": it, "ts": ts, "fut": fut}))
d = pd.concat(rows, ignore_index=True)
d["day"] = (d["ts"] + 3 * 3600) // 86400 - 20702
za, zb = zload(A), zload(B)
d = d.merge(za, on=["feed_id", "item_id"]).merge(zb, on=["feed_id", "item_id"], suffixes=("_a", "_b"))
d["dz"] = d["z_a"] - d["z_b"]
d["adz"] = d["dz"].abs()
q30 = np.quantile(d.groupby("feed_id")["ts"].first(), 0.30)
d["pub"] = d["ts"] <= q30
print(f"rows {len(d)}, future-show share {d['fut'].mean():.3f}; public share {d['pub'].mean():.3f}")
print("corr(z_a, z_b) all", round(np.corrcoef(d.z_a, d.z_b)[0, 1], 4))
for key in ["fut", "pub", "day"]:
    s = d.groupby(key).agg(n=("adz", "size"), mean_absdz=("adz", "mean"), mean_dz=("dz", "mean"))
    print(f"\nby {key}\n{s.round(4)}")
s = d.groupby(["pub", "fut"]).agg(n=("adz", "size"), mean_absdz=("adz", "mean"), mean_dz=("dz", "mean"))
print("\nby pub x fut\n", s.round(4))
# among rows with a future show: is the student moving scores along the channel direction? use top-5 by z_a vs z_b
for nm, zc in [("A", "z_a"), ("B", "z_b")]:
    d["r_" + nm] = d.groupby("feed_id")[zc].rank(ascending=False, method="first")
top = d[(d.r_A <= 5) | (d.r_B <= 5)]
print("\nrows in top-5 of either:", len(top), " share with future show among A-top5 %.3f, B-top5 %.3f" % (
    d.loc[d.r_A <= 5, "fut"].mean(), d.loc[d.r_B <= 5, "fut"].mean()))
print("future-show share overall %.3f" % d["fut"].mean())
