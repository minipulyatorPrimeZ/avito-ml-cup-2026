"""far_lead (s21, s22; --lead) против обычной башни far_imlp s21/s22/s23 (3 эп.).
val2 q>0.9 по дням 11/12/13 (будущее до конца 19.09: аналоги 27/28/29.09 привата), дальний val (окно «свой день»), парно по сидам и среднее 2 − среднее 3.
Аргумент — суффикс папок (по умолчанию пусто); можно передать список вида far_lead,far_lead_s22."""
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
LEAD = sys.argv[1].split(",") if len(sys.argv) > 1 else ["far_lead", "far_lead_s22"]
BASE = ["far_imlp", "far_imlp_s22", "far_imlp_s23"]


def per_feed(run, fn):
    p = R / run / fn
    if not p.exists():
        return None
    t = pq.read_table(p, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"])
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    return pd.Series(v, index=f)


def rep(nm, d):
    return f"{nm} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}"


for fn, title in (("val2_pred.parquet", "val2 q>0.9"), ("val_pred.parquet", "дальний val (окно «свой день»)")):
    S = {r: per_feed(r, fn) for r in LEAD + BASE}
    S = {k: v for k, v in S.items() if v is not None}
    have = [r for r in LEAD if r in S]
    if not have:
        print(f"{title}: нет предсказаний {LEAD}")
        continue
    idx = S[BASE[0]].index
    if fn.startswith("val2"):
        keep = meta.q.reindex(idx).values > 0.9
        idx = idx[keep]
    S = {k: v.reindex(idx) for k, v in S.items()}
    print(f"\n{title}: " + ", ".join(f"{k} {v.mean():.5f}" for k, v in S.items()), flush=True)
    for i, r in enumerate(have):
        d = S[r] - S[BASE[i]]
        print(f"  {r} − {BASE[i]}: {rep('все', d)}", flush=True)
    d = sum(S[r] for r in have) / len(have) - sum(S[r] for r in BASE) / 3
    line = f"  среднее {len(have)} lead − среднее 3 башен: {rep('все', d)}"
    if fn.startswith("val2"):
        dd = meta.day.reindex(idx).values
        line += " | " + " ".join(rep(f"д{k} ({['27', '28', '29'][k - 11]}.09)", d[dd == k]) for k in (11, 12, 13))
    print(line, flush=True)
