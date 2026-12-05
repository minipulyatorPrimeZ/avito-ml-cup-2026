"""nn_aux_dw (вес лент ~ ещё больше к длинным) против nn_aux_ist по длине ленты: двигает ли вес NDCG сегмента."""
import os, sys
os.environ["OMP_NUM_THREADS"]="2"
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np, pyarrow.parquet as pq
from pathlib import Path
from common import ndcg_per_feed
R = Path(r"D:\avitoTech\competition\runs")
def load(run):
    t = pq.read_table(R / run / "val_pred.parquet"); d = {k: t.column(k).to_numpy() for k in t.column_names}
    o = np.lexsort((d["item_id"], d["feed_id"])); return {k: v[o] for k, v in d.items()}
a, b = load("nn_aux_dw"), load("nn_aux_ist")
assert np.array_equal(a["feed_id"], b["feed_id"])
f, va = ndcg_per_feed(a["feed_id"], a["score"], a["target"]); _, vb = ndcg_per_feed(b["feed_id"], b["score"], b["target"])
uf, n = np.unique(a["feed_id"], return_counts=True); assert np.array_equal(uf, f)
d = va - vb
print(f"все: dw {va.mean():.5f} база {vb.mean():.5f} разность {d.mean():+.5f} ± {d.std()/np.sqrt(len(d)):.5f}")
# вес dw по длине ленты (среднее по строкам таблицы) и неявный вес батча ~ max(n, 47)
for lo, hi, w in [(1, 30, "0.5-0.9"), (31, 60, "0.7-1.4"), (61, 100, "0.7-1.55"), (101, 150, "0.8-1.8"), (151, 10**6, "1.0-2.06")]:
    k = (n >= lo) & (n <= hi)
    print(f"длина {lo}-{hi}: лент {k.mean():.3f}, вес dw {w}; NDCG базы {vb[k].mean():.4f}; dw - база {d[k].mean():+.5f} ± {d[k].std()/np.sqrt(k.sum()):.5f}")
