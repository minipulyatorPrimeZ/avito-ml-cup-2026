"""Судья привата J (Fable E) на val2 q>0.9, поток случайных лент: J = 0.38·Δ(c0, все) + 0.38·Δ(c1, дни 11–12) + 0.24·Δ(rnd, день 11);
Δ — бленд (среднее z) сетей с каналом минус бленд башен far_imlp s21/s22/s23 (val2_pred). Аргументы: группы сетей через пробел, сети в группе через запятую."""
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


def zs(run, fn):
    t = pq.read_table(R / run / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
    g = t.groupby("feed_id").score
    t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    return t


def nd(runs, fn):
    ts = [zs(r, fn) for r in runs]
    t = ts[0]
    for x in ts[1:]:
        assert np.array_equal(x.item_id.values, t.item_id.values)
    s = sum(x.z.values for x in ts) / len(ts)
    f, v = ndcg_per_feed(t.feed_id.values, s, t.target.values)
    out = pd.Series(v, index=f)
    return out[meta.q.reindex(out.index).values > 0.9]


import os
BASE = os.environ.get("JBASE", "far_imlp,far_imlp_s22,far_imlp_s23").split(",")
B = nd(BASE, "val2_pred.parquet")
day = meta.day.reindex(B.index).values
groups = [g.split(",") for g in sys.argv[1:]] or [["far_leadr", "far_leadr_s22"], ["far_lead", "far_lead_s22"]]
res = {}
for gr in groups:
    d0 = nd(gr, "val2_pred_rnd_c0.parquet") - B
    d1 = nd(gr, "val2_pred_rnd_c1.parquet") - B
    dr = nd(gr, "val2_pred_rnd.parquet") - B
    a = d0
    b = d1[(day == 11) | (day == 12)]
    c = dr[day == 11]
    J = 0.38 * a.mean() + 0.38 * b.mean() + 0.24 * c.mean()
    seJ = np.sqrt((0.38 * a.std() / np.sqrt(len(a))) ** 2 + (0.38 * b.std() / np.sqrt(len(b))) ** 2 + (0.24 * c.std() / np.sqrt(len(c))) ** 2)
    res[tuple(gr)] = (a, b, c)
    print(f"{'+'.join(gr)}: «29.09» c0 {a.mean():+.4f} ± {a.std() / np.sqrt(len(a)):.4f} | «28.09» c1 д11–12 {b.mean():+.4f} ± {b.std() / np.sqrt(len(b)):.4f} | "
          f"«27.09» rnd д11 {c.mean():+.4f} ± {c.std() / np.sqrt(len(c)):.4f} | J {J:+.4f} ± {seJ:.4f} (без учёта корреляции частей)", flush=True)
if len(groups) >= 2:
    k0, k1 = tuple(groups[0]), tuple(groups[1])
    parts = [res[k0][i] - res[k1][i] for i in range(3)]
    J = 0.38 * parts[0].mean() + 0.38 * parts[1].mean() + 0.24 * parts[2].mean()
    print(f"{'+'.join(k0)} − {'+'.join(k1)}: по частям " + " / ".join(f"{p.mean():+.4f} ± {p.std() / np.sqrt(len(p)):.4f}" for p in parts) + f" | J {J:+.4f}")
