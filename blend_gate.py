"""19.11 (H08): бленд с составом по дню ленты test — ленты дня GATE_DAY (29.09 = день 23, будущего почти нет) получают дополнительные сети
без канала будущего; остальные ленты — базовый состав. Сумма z-score в ленте, равные веса (как blend_eq.py).
val (весь — «свой день», аналог 29.09) считается с дополнительными сетями — это оценка выигрыша для лент дня 23.
  python3.10 blend_gate.py --runs runs\\a,runs\\b --extra runs\\c,runs\\d --data competition --out runs\\eq_x [--day 23]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util  # noqa: E402
from common import find_root, ndcg_per_feed, parts  # noqa: E402

_spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "04_blend.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)  # read_sorted, feed_z

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--extra", required=True)
ap.add_argument("--data", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--day", type=int, default=23)
a = ap.parse_args()


def zsum(runs, fn, cols):
    ref = s = None
    for r in [Path(x) for x in runs.split(",")]:
        v = B.read_sorted(r / fn, cols)
        if ref is None:
            ref, s = v, 0
        assert np.array_equal(ref["item_id"], v["item_id"]) and np.array_equal(ref["feed_id"], v["feed_id"])
        s = s + B.feed_z(v["feed_id"], v["score"].astype(np.float64))
    return ref, s


rv, sv0 = zsum(a.runs, "val_pred.parquet", ["feed_id", "item_id", "target", "score"])
_, sve = zsum(a.extra, "val_pred.parquet", ["feed_id", "item_id", "target", "score"])
v0 = ndcg_per_feed(rv["feed_id"], sv0, rv["target"])[1].mean()
v1 = ndcg_per_feed(rv["feed_id"], sv0 + sve, rv["target"])[1].mean()
rt, st0 = zsum(a.runs, "submission.parquet", ["feed_id", "item_id", "score"])
_, ste = zsum(a.extra, "submission.parquet", ["feed_id", "item_id", "score"])
# день ленты test
fid, ts = [], []
for f in parts(a.data, "test"):
    t = pq.read_table(f, columns=["feed_id", "timestamp"])
    fid.append(t.column("feed_id").to_numpy()); ts.append(t.column("timestamp").to_numpy())
fid, ts = np.concatenate(fid), np.concatenate(ts).astype(np.int64)
day = dict(zip(fid.tolist(), ((ts + 3 * 3600) // 86400 - 20702).tolist()))
gate = np.array([day[int(x)] == a.day for x in rt["feed_id"]])
st = st0 + np.where(gate, ste, 0.0)
a.out.mkdir(parents=True, exist_ok=True)
sub = pa.table({"feed_id": pa.array(rt["feed_id"].astype(np.int32)), "item_id": pa.array(rt["item_id"].astype(np.int32)),
                "score": pa.array(st.astype(np.float32))})
sample = pq.read_table(Path(find_root(a.data)) / "sample_submission.parquet", columns=["feed_id", "item_id"])
assert sample.num_rows == sub.num_rows and np.isfinite(st).all()
pq.write_table(sub, a.out / "submission.parquet")
shutil.copyfile(a.out / "submission.parquet", a.out / f"submission_{a.out.name}.parquet")
(a.out / "blend.json").write_text(json.dumps({"runs": a.runs.split(","), "extra_on_day": a.day, "extra": a.extra.split(","),
                                              "val_base": v0, "val_with_extra": v1, "test_rows_gated": float(gate.mean())}, indent=2))
print(f"{a.out}: val база {v0:.5f}, с доп. сетями {v1:.5f} ({v1 - v0:+.5f}); строк test с доп. сетями {gate.mean():.3f}")
