"""05.12 J1: собрать K1-ученика из 5 фолд-моделей. val — склейка OOF (каждый фолд предсказал только свои ленты),
test — сумма z-score 5 фолд-моделей в ленте. Выход: runs\\<base>_k1\\{val_pred,submission}.parquet.
python k1_aggregate.py <base_run>"""
import sys, json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
base = sys.argv[1]
folds = [R / f"k1lo_{base}_f{k}" for k in range(5)]
assert all((f / "pred_last.ok").exists() for f in folds), "не все фолды готовы"


def fz(feed, s):
    st = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    g = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(feed)]))
    n = np.bincount(g); m = np.bincount(g, s) / n
    v = np.bincount(g, (s - m[g]) ** 2) / n
    return (s - m[g]) / (np.sqrt(v[g]) + 1e-9)


def rd(p, cols):
    t = pq.read_table(p, columns=cols).to_pandas()
    return t.sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)


vb = rd(R / base / "val_pred.parquet", ["feed_id", "item_id", "target", "score"])
parts = [rd(f / "val_pred.parquet", ["feed_id", "item_id", "target", "score"]) for f in folds]
fs = [set(p.feed_id.unique()) for p in parts]
assert sum(len(s) for s in fs) == len(set().union(*fs)) == vb.feed_id.nunique(), "фолды val пересекаются или не покрывают val"
v = __import__("pandas").concat(parts).sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
assert np.array_equal(v[["feed_id", "item_id"]].values, vb[["feed_id", "item_id"]].values)
out = R / f"{base}_k1lo"; out.mkdir(exist_ok=True)
pq.write_table(pa.table({"feed_id": v.feed_id.values.astype(np.int32), "item_id": v.item_id.values.astype(np.int32),
                         "target": v.target.values.astype(np.int8), "score": v.score.values.astype(np.float32)}), out / "val_pred.parquet")
tt = [rd(f / "submission.parquet", ["feed_id", "item_id", "score"]) for f in folds]
for t in tt[1:]:
    assert np.array_equal(t[["feed_id", "item_id"]].values, tt[0][["feed_id", "item_id"]].values)
feed = tt[0].feed_id.values
s = sum(fz(feed, t.score.values.astype(np.float64)) for t in tt).astype(np.float32)
pq.write_table(pa.table({"feed_id": feed.astype(np.int32), "item_id": tt[0].item_id.values.astype(np.int32), "score": s}), out / "submission.parquet")
_, a = ndcg_per_feed(vb.feed_id.values, vb.score.values, vb.target.values)
_, b = ndcg_per_feed(v.feed_id.values, v.score.values, v.target.values)
d = np.asarray(b) - np.asarray(a)
print(f"val base {np.mean(a):.5f}  K1-OOF {np.mean(b):.5f}  diff {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}  (лент {len(d)})")
json.dump({"base": base, "val_base": float(np.mean(a)), "val_k1": float(np.mean(b)), "diff": float(d.mean())}, open(out / "k1.json", "w"))
