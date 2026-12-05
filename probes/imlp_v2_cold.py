"""Где на val2 выигрыш --item-mlp: по доле холодных кандидатов ленты (холодный = нет в индексе covis, которым пользуется дальняя сеть
для строк дней 11–13, т.е. P2 = дни 0–8; флаг x[:, 2] == 0) и по позитиву (холоден ли кликнутый товар).
Сравнение: среднее NDCG 3 сидов far_imlp − 3 сидов far_f32, ленты q > 0.9 и все."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

V2 = Path(r"D:\avitoTech\val2")
R = r"D:\avitoTech\competition\runs"
rows = []
for f in sorted(glob.glob(str(V2 / "train" / "impressions" / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "item_id", "target"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    y = t.column("target").combine_chunks().flatten().to_numpy()
    x = np.load(V2 / "covis_nn" / "train" / (Path(f).name + ".npz"))["x"]
    cold = x[:, 2].astype(np.float32) == 0
    for r, fid in enumerate(t.column("feed_id").to_numpy()):
        c = cold[off[r]:off[r + 1]]
        yy = y[off[r]:off[r + 1]] > 0
        rows.append((int(fid), c.mean(), c[yy].mean() if yy.any() else np.nan))
cs = pd.DataFrame(rows, columns=["feed_id", "cold", "pos_cold"]).set_index("feed_id")
m = np.load(V2 / "meta.npz")
q = pd.Series(m["q"], index=m["feed_id"])
print(f"лент {len(cs)}, доля холодных кандидатов {cs.cold.mean():.3f}, холодных позитивов {cs.pos_cold.mean():.3f}", flush=True)


def nd(run):
    t = pd.read_parquet(rf"{R}\{run}\val2_pred.parquet").sort_values(["feed_id", "item_id"], kind="stable")
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    return pd.Series(v, index=f)


d = sum(nd(r) for r in ("far_imlp", "far_imlp_s22", "far_imlp_s23")) / 3 - sum(nd(r) for r in ("far_f32", "far_f32_s22", "far_f32_s23")) / 3
c = cs.reindex(d.index)
qq = q.reindex(d.index).values > 0.9
for nm, mk in (("все", np.ones(len(d), bool)), ("q>0.9", qq)):
    dv, cv, pc = d.values[mk], c.cold.values[mk], c.pos_cold.values[mk]
    qs = np.quantile(cv, [1 / 3, 2 / 3])
    terc = [f"{dv[(cv > lo) & (cv <= hi)].mean():+.4f} (хол. {cv[(cv > lo) & (cv <= hi)].mean():.2f})" for lo, hi in ((-1, qs[0]), (qs[0], qs[1]), (qs[1], 2))]
    pw, pcold = dv[pc == 0], dv[pc > 0]
    print(f"{nm:6s} по доле холодных: {' / '.join(terc)} | позитив знакомый {pw.mean():+.4f} ± {pw.std() / np.sqrt(len(pw)):.4f} (n {len(pw)}), "
          f"позитив холодный {pcold.mean():+.4f} ± {pcold.std() / np.sqrt(len(pcold)):.4f} (n {len(pcold)})", flush=True)
