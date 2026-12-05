"""17.11: DropoutNet (--cf-drop 0.3) против базы far_imlp: K-far на val3 (j_far.py) + обычный NDCG по лентам с холодным / знакомым позитивом
на val3 (ленты ранкера дней 11–13), val2 q>0.9 (случайные ленты дней 11–13) и дальнем val. Холодный кандидат — нет в covis-индексе окна строки (x[:,2] == 0;
val3/val2 — индекс P2, дальний val — x2)."""
import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
A = sys.argv[1].split(",") if len(sys.argv) > 2 else ["far_imlp_cfd", "far_imlp_cfd_s22"]
B = sys.argv[2].split(",") if len(sys.argv) > 2 else ["far_imlp", "far_imlp_s22"]  # те же сиды и тот же размер бленда (s23 дал бы базе фору ансамбля)


def cold_map(root, split, key):
    out = []
    for f in parts(root, split):
        t = pq.read_table(f, columns=["feed_id", "item_id"])
        off = t.column("item_id").combine_chunks().offsets.to_numpy()
        cvd = Path(root) / "covis_nn" / split if "val2" in root or "val3" in root else Path(r"D:\avitoTech\feats\covis_nn") / split
        x = np.load(cvd / (Path(f).name + ".npz"))[key]
        out.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                                 "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(), "cold": x[:, 2] == 0}))
    return pd.concat(out).drop_duplicates(["feed_id", "item_id"])


def blend(runs, fn):
    ts = []
    for r in runs:
        t = pq.read_table(R / r / fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
        g = t.groupby("feed_id").score
        t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
        ts.append(t)
    t = ts[0][["feed_id", "item_id", "target"]].copy()
    t["s"] = sum(x.z.values for x in ts) / len(ts)
    return t


def split_report(nm, fn, cm, qfilter=None):
    a, b = blend(A, fn), blend(B, fn)
    assert np.array_equal(a.item_id.values, b.item_id.values)
    fa, va = ndcg_per_feed(a.feed_id.values, a.s.values, a.target.values)
    fb, vb = ndcg_per_feed(b.feed_id.values, b.s.values, b.target.values)
    d = pd.Series(va - vb, index=fa)
    m = a.merge(cm, on=["feed_id", "item_id"], how="left")
    pc = m[m.target > 0].groupby("feed_id").cold.mean().reindex(d.index)
    if qfilter is not None:
        keep = qfilter(d.index)
        d, pc = d[keep], pc[keep]
    out = [f"все {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}"]
    for lab, mk in (("позитив знакомый", pc.values == 0), ("позитив холодный", pc.values == 1)):
        x = d[mk]
        out.append(f"{lab} {x.mean():+.4f} ± {x.std() / np.sqrt(len(x)):.4f} ({len(x)})")
    print(f"{nm:28s} " + " | ".join(out), flush=True)


pairs = [(",".join(A), ",".join(B))] + ([(x, y) for x, y in zip(A, B)] if len(A) == len(B) > 1 else [])
for xa, xb in pairs:
    r = subprocess.run([sys.executable, r"D:\avitoTech\tmp\fable\j_far.py", xa, xb], capture_output=True, text=True, encoding="utf-8")
    out = r.stdout.strip().splitlines()
    print("\n".join(out if xa == pairs[0][0] else [l for l in out if l.startswith(("A =", "B =", "K-far"))]), r.stderr.strip()[-2000:] if r.returncode else "", flush=True)
split_report("val3 (ленты ранкера)", "val2_pred_v3.parquet", cold_map(r"D:\avitoTech\val3", "train", "x"))
m = np.load(r"D:\avitoTech\val2\meta.npz")
q = pd.Series(m["q"], index=m["feed_id"])
split_report("val2 q>0.9", "val2_pred.parquet", cold_map(r"D:\avitoTech\val2", "train", "x"), lambda idx: q.reindex(idx).values > 0.9)
split_report("дальний val", "val_pred.parquet", cold_map(r"D:\avitoTech\competition\competition", "val", "x2"))
