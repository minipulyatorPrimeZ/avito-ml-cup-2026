#!/usr/bin/env python3
"""Бленд с РАВНЫМИ весами (z-score в ленте), без подбора по val: NDCG на val + локальный экспорт.
  python blend_eq.py --runs runs\a,runs\b --data "D:\...\competition" --out runs\eq_x"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_root, ndcg  # noqa: E402

spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "04_blend.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--data", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
data = find_root(a.data)
sv = st = rv = rt = None
for r in [Path(x) for x in a.runs.split(",")]:
    vp = r / "oof_val.parquet" if (r / "oof_val.parquet").exists() else r / "val_pred.parquet"
    v = B.read_sorted(vp, ["feed_id", "item_id", "target", "score"])
    t = B.read_sorted(r / "submission.parquet", ["feed_id", "item_id", "score"])
    if rv is None:
        rv, rt, sv, st = v, t, 0, 0
    assert np.array_equal(rv["item_id"], v["item_id"]) and np.array_equal(rt["item_id"], t["item_id"])
    sv = sv + B.feed_z(v["feed_id"], v["score"].astype(np.float64))
    st = st + B.feed_z(t["feed_id"], t["score"].astype(np.float64))
score = ndcg(rv["feed_id"], sv, rv["target"])
a.out.mkdir(parents=True, exist_ok=True)
sub = pa.table({"feed_id": pa.array(rt["feed_id"].astype(np.int32)), "item_id": pa.array(rt["item_id"].astype(np.int32)),
                "score": pa.array(st.astype(np.float32))})
sample = pq.read_table(data / "sample_submission.parquet", columns=["feed_id", "item_id"])
assert sample.num_rows == sub.num_rows and np.isfinite(st).all()
pq.write_table(sub, a.out / "submission.parquet")
import shutil
shutil.copyfile(a.out / "submission.parquet", a.out / f"submission_{a.out.name}.parquet")   # копия для загрузки на сайт
(a.out / "blend.json").write_text(json.dumps({"runs": a.runs.split(","), "weights": "equal", "val_ndcg": score}, indent=2))
print(f"{a.out}: val NDCG (равные веса) = {score:.5f}")
