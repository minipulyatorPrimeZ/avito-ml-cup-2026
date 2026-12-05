"""Channel g for the blends: g = future_residual * has_next (raw logit difference, no normalisation, 0 uncovered).

Pipeline B helper (new file). The formula and the checks follow n94_f5gate (load_channel / PROTOCOL "g"):
future_residual = logit(full) - logit(control) is written by channel.py into <work>/{val,test}_channel.parquet.
The blends add 0.8 * g (column g_Z in the probe21 member table) without any per-feed normalisation.
"""
import os
from pathlib import Path

import numpy as np
import polars as pl

KEY = ["feed_id", "item_id"]


def main():
    work = Path(os.environ.get("AVITO_G_WORK", str(Path(os.environ.get("AVITO_WORK", "work")) / "g_channel")))
    out = Path(os.environ.get("AVITO_RUNS", "runs")) / "g_channel"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("val", 1_389_971), ("test", 2_904_806)):
        ch = pl.read_parquet(work / f"{split}_channel.parquet", columns=KEY + ["future_residual", "has_next"]).sort(KEY)
        assert len(ch) == rows and ch.select(KEY).is_unique().all(), split
        res = ch["future_residual"].to_numpy().astype(np.float64)
        has = ch["has_next"].to_numpy()
        assert np.isfinite(res).all() and set(np.unique(has)).issubset({0, 1}), split
        g = res * has.astype(np.float64)
        ch.select(KEY).with_columns(pl.Series("g", g)).write_parquet(out / f"g_{split}.parquet")
        print(split, rows, "covered", float(has.mean()))


if __name__ == "__main__":
    main()
