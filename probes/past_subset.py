"""far_past − far_tau3w1 на лентах с прошлыми показами (окно 2) и без них; также far_feq по длине ленты."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
DATA = r"D:\avitoTech\competition\competition"


def nd(run):
    t = pq.read_table(R / run / "val_pred.parquet").to_pandas()
    f, v = ndcg_per_feed(t.feed_id.values, t.score.values, t.target.values)
    n = t.groupby("feed_id").size()
    return dict(zip(f.tolist(), v.tolist())), n


has, day = {}, {}
for f in parts(DATA, "val"):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id"])
    a = t.column("item_id").combine_chunks()
    off = a.offsets.to_numpy()
    z = np.load(Path(r"D:\avitoTech\feats\past_nn\val") / (Path(f).name + ".npz"))
    m = np.zeros(off[-1], bool)
    m[z["idx2"]] = True
    for r, (fid, ts) in enumerate(zip(t.column("feed_id").to_numpy(), t.column("timestamp").to_numpy())):
        has[int(fid)] = bool(m[off[r]])
        day[int(fid)] = int((int(ts) + 3 * 3600) // 86400 - 20702)
base, ln = nd("far_tau3w1")
for run in ("far_past", "far_feq", "far_f32"):
    x, _ = nd(run)
    fids = np.array(sorted(base))
    d = np.array([x[i] - base[i] for i in fids])
    hp = np.array([has[i] for i in fids])
    L = ln.loc[fids].values
    dd = np.array([day[i] for i in fids])
    out = [f"{run}: все {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}"]
    for nm, m in (("с прошлым", hp), ("без прошлого", ~hp)):
        out.append(f"{nm} ({m.mean():.3f}) {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(m.sum()):.4f} "
                   f"[д16 {d[m & (dd == 16)].mean():+.4f}, д18 {d[m & (dd == 18)].mean():+.4f}]")
    for lo, hi in ((0, 51), (51, 101), (101, 201), (201, 10000)):
        m = (L >= lo) & (L < hi)
        out.append(f"длина {lo}-{hi - 1} ({m.mean():.2f}) {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(m.sum()):.4f}")
    print("\n  ".join(out), flush=True)
