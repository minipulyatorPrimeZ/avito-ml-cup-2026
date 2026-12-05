"""Варианты башни (3 эп., дальний режим): FiLM по категории (far_ifilm s21/s22), ширина 4d (far_imlp_h4 s21/s22) против обычной башни far_imlp s21/s22/s23.
Дальний val и val2 q > 0.9: парно с тем же сидом, и среднее 2 против среднего 3; база без башни far_f32 s21/s22/s23 для масштаба."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
m = np.load(r"D:\avitoTech\val2\meta.npz")
q = pd.Series(m["q"], index=m["feed_id"])


def per_feed(run, fn):
    t = pq.read_table(R / run / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"])
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    s = pd.Series(v, index=f)
    if fn.startswith("val2"):
        s = s[q.reindex(s.index).values > 0.9]
    return s


RUNS = {"imlp": ["far_imlp", "far_imlp_s22", "far_imlp_s23"], "film": ["far_ifilm", "far_ifilm_s22"],
        "h4": ["far_imlp_h4", "far_imlp_h4_s22"], "base": ["far_f32", "far_f32_s22", "far_f32_s23"]}
for fn, nm in (("val_pred.parquet", "дальний val"), ("val2_pred.parquet", "val2 q>0.9")):
    S = {r: per_feed(r, fn) for rr in RUNS.values() for r in rr}
    print(f"\n{nm}: " + ", ".join(f"{r} {S[r].mean():.5f}" for rr in RUNS.values() for r in rr), flush=True)
    ref = sum(S[r] for r in RUNS["imlp"]) / 3
    for k in ("film", "h4", "base"):
        rr = RUNS[k]
        pair = [S[rr[i]] - S[RUNS["imlp"][i]] for i in range(len(rr))]
        txt = " | ".join(f"s{21 + i}: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}" for i, d in enumerate(pair))
        d = sum(S[r] for r in rr) / len(rr) - ref
        print(f"  {k:5s} − башня (тот же сид) {txt} | среднее {len(rr)} − среднее 3 башен {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)
