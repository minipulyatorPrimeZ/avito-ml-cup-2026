"""Парное сравнение на val2 по лентам: среднее группы A против среднего группы B (NDCG одиночных сетей), все ленты и q > 0.9, по дням.
  python val2_paired.py far_imlp,far_imlp_s22 far_f32,far_f32_s22,far_f32_s23"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = r"D:\avitoTech\competition\runs"
m = np.load(r"D:\avitoTech\val2\meta.npz")
meta = pd.DataFrame({"q": m["q"], "day": m["day"]}, index=m["feed_id"])


def nd(run):
    t = pd.read_parquet(rf"{R}\{run}\val2_pred.parquet").sort_values(["feed_id", "item_id"], kind="stable")
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    return pd.Series(v, index=f)


A, B = sys.argv[1].split(","), sys.argv[2].split(",")
S = {r: nd(r) for r in A + B}
for r in A + B:
    s = S[r]
    print(f"  {r:16s} все {s.mean():.5f} | q>0.9 {s[meta.q.reindex(s.index).values > 0.9].mean():.5f}")
d = sum(S[r] for r in A) / len(A) - sum(S[r] for r in B) / len(B)
q = meta.q.reindex(d.index).values
day = meta.day.reindex(d.index).values
for nm, mk in (("все", np.ones(len(d), bool)), ("q>0.9", q > 0.9), ("q 0.5–0.9", (q > 0.5) & (q <= 0.9))):
    x = d.values[mk]
    by = " ".join(f"д{dd} {d.values[mk & (day == dd)].mean():+.4f}" for dd in (11, 12, 13))
    print(f"  A − B {nm:10s} {x.mean():+.4f} ± {x.std() / np.sqrt(len(x)):.4f} (лент {len(x)}) | {by}")
for a in A:
    for b in B:
        x = (S[a] - S[b])
        mk = meta.q.reindex(x.index).values > 0.9
        print(f"  {a} − {b}: q>0.9 {x.values[mk].mean():+.4f} ± {x.values[mk].std() / np.sqrt(mk.sum()):.4f}")
