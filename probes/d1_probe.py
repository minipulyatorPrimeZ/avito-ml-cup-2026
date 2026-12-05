"""Fable D1: far_d256_e6 (pair вдвое шире, lr 5e-4, 6 эп.) против far_imlp_e6 / far_imlp_e6_s22 — дальний val и val2 q>0.9, парно; train-loss по эпохам из логов."""
import re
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


def pf(run, fn):
    t = pq.read_table(R / run / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"])
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    s = pd.Series(v, index=f)
    return s[q.reindex(s.index).values > 0.9] if fn.startswith("val2") else s


X, B = "far_d256_e6", ["far_imlp_e6", "far_imlp_e6_s22"]
for fn, nm in (("val_pred.parquet", "дальний val"), ("val2_pred.parquet", "val2 q>0.9")):
    S = {r: pf(r, fn) for r in [X] + B}
    out = [f"{X} {S[X].mean():.5f}"] + [f"{b} {S[b].mean():.5f}" for b in B]
    ds = [S[X] - S[b] for b in B]
    dm = S[X] - (S[B[0]] + S[B[1]]) / 2
    print(f"{nm}: " + ", ".join(out) + " | " + " | ".join(f"− {b} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}" for b, d in zip(B, ds))
          + f" | − среднее {dm.mean():+.4f} ± {dm.std() / np.sqrt(len(dm)):.4f}", flush=True)


def ep_loss(run):
    txt = Path(rf"D:\avitoTech\competition\runs_{run}.log").read_text(encoding="utf-8", errors="ignore")
    res = {}
    for mm in re.finditer(r"эп (\d+)/\d+ .*? loss ([\d.]+)", txt):
        res.setdefault(int(mm.group(1)), []).append(float(mm.group(2)))
    return {k: np.mean(v) for k, v in sorted(res.items())}


L = {r: ep_loss(r) for r in [X] + B}
print("train-loss по эпохам (среднее строк прогресса): " + " | ".join(f"{r}: " + " ".join(f"{v:.4f}" for v in L[r].values()) for r in L))
