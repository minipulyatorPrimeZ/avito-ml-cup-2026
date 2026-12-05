"""Assemble the "triple" R4 + TAB23 + 1/2 TAB29 from member score vectors.

Source: replay.py of the probe21 member-score release (Gleb, 20.11.2026; local copy D:/avito/probe21/unz/replay.py),
same formulas as fedos/packages/g148_hvz_blend/hvz_lib.py::replay. Pipeline B changes: CLI over two input tables,
an extra closed form `triple_closed()` and the per-member basket helper; the replay itself is unchanged.

Inputs: lastval.parquet / test.parquet sorted by (feed_id, item_id), one row per candidate, columns
  D23, D29, TAB53n, TAB23, TAB29 : member baskets (per-feed z-mean of zero-shot EMA e12 and K1 OOF/test means)
                                   TAB53n = zero + K1s7, TAB23 = zero + K1s7 + K1s3, TAB29 = zero + K1s7
  g_Z    : channel g, raw (no normalisation), weight 0.8
  P5_Z   : per-feed z of the P5-398 tree (cancels in the triple, needed only for P43/P43B parity)
  R4_raw : raw FP32 score of R4 (mean of 5 seeds)
Algebra: triple = P43B + rec(TAB23, half) - rec(D23, TAB53n) + 0.1*(z(R4_raw) - P5_Z)
               = rec(TAB23, rec(TAB53n, TAB29)) + 0.8*g_Z + 0.1*z(R4_raw)
so D23, D29 and P5 cancel; the closed form needs only TAB23, TAB29, TAB53n, R4_raw, g_Z.
The published test file was exported with unique ranks (to_unique_ranks, tiebreak f1) -> SHA be2d31184f30...

Usage:
  python assemble_triple.py --folder $AVITO_RUNS/triple_inputs --check      # replay parity of the 9 stored vectors
  python assemble_triple.py --folder $AVITO_RUNS/triple_inputs --out $AVITO_RUNS/triple   # writes triple_{val,test}.parquet
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def feed_starts(feed):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    return start, np.diff(np.r_[start, len(feed)])


def make_z(feed):
    start, counts = feed_starts(feed)

    def z(scores):
        center = np.asarray(scores, dtype=np.float64)
        center = center - np.repeat(np.add.reduceat(center, start) / counts, counts)
        var = np.add.reduceat(center * center, start) / np.maximum(counts - 1, 1)
        return center / np.repeat(np.maximum(np.sqrt(var), 1e-9), counts)

    return z


def basket(z, *members):
    """Equal-weight basket after per-feed z (zero-shot EMA, K1s7[, K1s3]); rec() re-normalises anyway."""
    return z(np.mean([z(m) for m in members], axis=0))


def replay(table, test):
    """Unchanged probe21 replay: returns the nine stored vectors."""
    z = make_z(table.feed_id.to_numpy())

    def rec(left, right):
        return z((z(left) + z(right)) / 2)

    original_rec = rec(table.D23, table.D29)
    p43b_rec = rec(table.D23, table.TAB53n)
    g = table.g_Z.to_numpy()
    p5 = table.P5_Z.to_numpy()
    r4 = z(table.R4_raw)
    half = rec(table.TAB53n, table.TAB29)
    p43 = original_rec + .8 * g + .1 * p5
    p43b = p43 + (p43b_rec - original_rec)
    correction = .1 * (r4 - p5)
    left = p43b + (rec(table.TAB23, table.TAB53n) - p43b_rec)
    right = p43b + (rec(table.D23, half) - p43b_rec)
    triple = p43b + (rec(table.TAB23, half) - p43b_rec)
    pure_r4 = p43b + correction
    r4_half = right + correction
    if test:
        pure_r4 = (original_rec + .8 * g + .1 * r4) + (p43b_rec - original_rec)
        r4_half = pure_r4 + (right - p43b)
    return {
        "R4_Z": r4, "TAB53n_TAB29_half": half, "P43": p43, "P43B": p43b, "R4": pure_r4,
        "TAB23_e12": left, "TAB29_TAB53n_e12": right,
        "R4_TAB29_e12": r4_half, "R4_TAB23_TAB29": triple + correction,
    }


def triple_closed(table):
    """Closed form; equals replay()['R4_TAB23_TAB29'] up to float64 rounding."""
    z = make_z(table.feed_id.to_numpy())

    def rec(left, right):
        return z((z(left) + z(right)) / 2)

    return rec(table.TAB23, rec(table.TAB53n, table.TAB29)) + .8 * table.g_Z.to_numpy() + .1 * z(table.R4_raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path,
                        default=Path(os.environ.get("AVITO_RUNS", "runs")) / "triple_inputs",
                        help="lastval.parquet and test.parquet with the member columns")
    parser.add_argument("--check", action="store_true", help="assert the stored replay columns bit-exactly")
    parser.add_argument("--out", type=Path, help="write triple_val.parquet / triple_test.parquet here")
    args = parser.parse_args()
    for name, rows, feeds in (("lastval", 1_389_971, 14_423), ("test", 2_904_806, 28_595)):
        path = args.folder / (name + ".parquet")
        columns = ["feed_id", "item_id", "D23", "D29", "TAB53n", "TAB23", "TAB29", "g_Z", "P5_Z", "R4_raw"]
        table = pd.read_parquet(path, columns=columns)
        assert (len(table), table.feed_id.nunique()) == (rows, feeds)
        assert not table.duplicated(["feed_id", "item_id"]).any()
        ix = np.lexsort((table.item_id, table.feed_id))
        np.testing.assert_array_equal(ix, np.arange(rows))
        vectors = replay(table, name == "test")
        if args.check:
            for column, expected in vectors.items():
                stored = pd.read_parquet(path, columns=[column])[column].to_numpy()
                np.testing.assert_array_equal(stored, expected, err_msg=f"{name}/{column}")
        closed = triple_closed(table)
        gap = float(np.max(np.abs(closed - vectors["R4_TAB23_TAB29"])))
        print(f"{name}: {rows} rows, {feeds} feeds; closed-form max |diff| {gap:.3e}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            frame = table[["feed_id", "item_id"]].copy()
            frame["triple"] = vectors["R4_TAB23_TAB29"]
            frame["triple_nog"] = vectors["R4_TAB23_TAB29"] - .8 * table.g_Z.to_numpy()
            frame.to_parquet(args.out / f"triple_{'val' if name == 'lastval' else 'test'}.parquet", index=False)
        del table, vectors, closed, ix


if __name__ == "__main__":
    main()
