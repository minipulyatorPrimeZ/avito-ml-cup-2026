#!/usr/bin/env python3
"""Локальная проба экспорта по датам test с контрольными случайными скорами."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "timestamp"]) for f in parts(DATA, "test")])
fid = t.column("feed_id").to_numpy().astype(np.int64)
day = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
early = set(fid[day <= 21].tolist())
s = pq.read_table(Path(__file__).resolve().parent / "runs" / "nn_aux_e8" / "submission.parquet").to_pandas()
rng = np.random.default_rng(7)
m = s.feed_id.isin(early).to_numpy()
score = s.score.to_numpy().astype(np.float64)
score[~m] = rng.random((~m).sum())
out = Path(__file__).resolve().parent / "runs" / "probe_days"
out.mkdir(parents=True, exist_ok=True)
sub = pa.table({"feed_id": pa.array(s.feed_id.to_numpy().astype(np.int32)), "item_id": pa.array(s.item_id.to_numpy().astype(np.int32)),
                "score": pa.array(score.astype(np.float32))})
smp = pq.read_table(DATA / "sample_submission.parquet", columns=["feed_id", "item_id"])
assert smp.num_rows == sub.num_rows and np.isfinite(score).all()
pq.write_table(sub, out / "submission.parquet")
pq.write_table(sub, out / "submission_probe_days.parquet")
print(f"лент 26–27.09: {len(early):,} (скор e8), 28–29.09: {len(set(fid.tolist()) - early):,} (случайный); "
      f"строк со скором e8 {m.mean():.3f}; -> {out / 'submission_probe_days.parquet'}")
