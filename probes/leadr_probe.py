"""far_leadr (признаки будущего для обучения на потоке случайных лент, как test) против far_lead (поток всех лент train) и башни far_imlp — на val2 q>0.9
с потоком случайных лент (val2_pred_rnd; у far_imlp поток не нужен — val2_pred) по дням 11/12/13, и дальний val (окно «свой день»)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
m = np.load(r"D:\avitoTech\val2\meta.npz")
meta = pd.DataFrame({"q": m["q"], "day": m["day"]}, index=m["feed_id"])


def pf(run, fn, v2=True):
    t = pq.read_table(R / run / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"])
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    s = pd.Series(v, index=f)
    return s[meta.q.reindex(s.index).values > 0.9] if v2 else s


def rep(nm, x, dd=None):
    s = f"  {nm:34s} {x.mean():+.4f} ± {x.std() / np.sqrt(len(x)):.4f}"
    if dd is not None:
        s += " | " + " ".join(f"д{k} {x[dd == k].mean():+.4f} ± {x[dd == k].std() / np.sqrt((dd == k).sum()):.4f}" for k in (11, 12, 13))
    print(s, flush=True)


B = sum(pf(r, "val2_pred.parquet") for r in ["far_imlp", "far_imlp_s22", "far_imlp_s23"]) / 3
LD = sum(pf(r, "val2_pred_rnd.parquet") for r in ["far_lead", "far_lead_s22"]) / 2
have = [r for r in ["far_leadr", "far_leadr_s22"] if (R / r / "val2_pred_rnd.parquet").exists()]
LR = sum(pf(r, "val2_pred_rnd.parquet") for r in have) / len(have)
dd = meta.day.reindex(B.index).values
print(f"val2 q>0.9, поток случайных лент: башня {B.mean():.5f}, far_lead {LD.mean():.5f}, far_leadr ({len(have)} сид.) {LR.mean():.5f}", flush=True)
rep("far_leadr − башня", LR - B, dd)
rep("far_lead − башня (для сравнения)", LD - B, dd)
rep("far_leadr − far_lead", LR - LD, dd)
Bv = sum(pf(r, "val_pred.parquet", False) for r in ["far_imlp", "far_imlp_s22", "far_imlp_s23"]) / 3
LRv = sum(pf(r, "val_pred.parquet", False) for r in have) / len(have)
rep("дальний val «свой день»: far_leadr − башня", LRv - Bv)
