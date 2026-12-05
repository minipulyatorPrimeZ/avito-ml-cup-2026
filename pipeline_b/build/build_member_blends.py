"""Local TEST assembly of No. 8, S989 and H3 from the saved model scores.

Arithmetic comes from eval_me16dedup_s989.py and h3_build.py. No training
or downloads. The input file names and SHA-256 are in manifest.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import Feeds, keyof, log, peak_mb, read_keyed, sha256, wait_mem, write_sub_polars, wzp

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["feed_id", "item_id"]


def feed_z(values, feeds):
    values = np.asarray(values, dtype=np.float64)
    centered = values - np.repeat(np.add.reduceat(values, feeds.st) / feeds.ct, feeds.ct)
    var = np.add.reduceat(centered * centered, feeds.st) / np.maximum(feeds.ct - 1, 1)
    return centered / np.repeat(np.maximum(np.sqrt(var), 1e-9), feeds.ct)


def hwzrp(values, feeds):
    clipped = feed_z(np.clip(feed_z(values, feeds), -3, 3), feeds)
    rank = (
        pl.DataFrame({"feed": feeds.fi, "score": values})
        .select(pl.col("score").rank("average").over("feed"))
        .get_column("score").to_numpy()
    )
    fractions = np.clip((rank - 0.5) / np.repeat(feeds.ct, feeds.ct), 1e-6, 1 - 1e-6)
    return feed_z(0.5 * clipped + 0.5 * feed_z(ndtri(fractions), feeds), feeds)


def to_unique_ranks(score, f1, item, feeds):
    order = np.lexsort((item, -f1, -score, feeds.fi))
    ranks = np.empty(len(order), dtype=np.float32)
    ranks[order] = np.repeat(feeds.ct + feeds.st, feeds.ct) - np.arange(len(order))
    return ranks


def candidate8(load, z, cold_weight, probe):
    def mix(name):
        return z(0.5 * z(load(name + "_tr")) + 0.5 * z(load(name + "_out")))

    def basket(*members):
        return z(sum(z(member) for member in members) / len(members))

    left = basket(mix("ds70"), mix("ds71"), mix("ds72"), mix("ds73"),
                  load("s973_out"), load("nof13"), mix("v2"))
    pl80, pl81, ds4s = mix("pl80"), mix("pl81"), mix("ds4s")
    right = basket(load("s981_t_out"), pl80, pl81, ds4s)
    core = basket(pl81, pl80, ds4s, mix("sc"))
    injected = z(load("s981v2_out"))
    c6h = z(0.8 * z(0.5 * left + 0.5 * right) + 0.2 * injected)
    core = z(0.6 * core + 0.4 * injected)

    g = probe["g_Z"].to_numpy()
    nog = probe["R4_TAB23_TAB29"].to_numpy() - 0.8 * g
    c6_nog = z(0.5 * z(nog) + 0.5 * c6h)
    mf75 = z(0.75 * core + 0.20 * z(load("g146")) + 0.05 * z(load("tab_hist")))
    return z((1.0 - cold_weight) * c6_nog + cold_weight * mf75) + 0.8 * g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts_outside_git")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    wait_mem()
    manifest = json.loads((ROOT / "pipeline_b/manifest.json").read_text(encoding="utf-8"))
    outputs = {entry["name"]: entry for entry in manifest["member_blend_outputs"]}
    paths = {}
    for entry in manifest["member_blend_inputs"]:
        path = args.artifacts / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        paths[entry["name"]] = path

    base = pl.read_parquet(args.artifacts / "artifacts_b/inputs/base_test.parquet",
                           columns=[*KEYS, "cold"]).sort(KEYS)
    feed, item = (base[c].to_numpy() for c in KEYS)
    key, feeds = keyof(feed, item), Feeds(feed)
    probe = pl.read_parquet(args.artifacts / "probe21/test.parquet",
                            columns=[*KEYS, "R4_TAB23_TAB29", "g_Z"]).sort(KEYS)
    if not base.select(KEYS).equals(probe.select(KEYS)):
        raise ValueError("base_test and probe21 keys differ")

    def load(name):
        return read_keyed(paths[name], key)

    def z(values):
        return feed_z(values, feeds)

    cold_fraction = np.add.reduceat(base["cold"].to_numpy(), feeds.st, dtype=np.int64) / feeds.ct
    cold_weight = np.minimum(cold_fraction[feeds.fi] / 0.5, 1)
    raw8 = candidate8(load, z, cold_weight, probe)
    f1 = load("f1")
    del base, probe, cold_weight
    ez = (1.0 - 0.16) * hwzrp(raw8, feeds) + 0.16 * hwzrp(z(load("s989_member")), feeds)
    def write(name, scores):
        expected = outputs[name]
        path = args.out / (name + ".parquet")
        digest = write_sub_polars(path, feed, item, scores, expected["row_group_sizes"])
        log(f"{name}: {digest}")
        if digest != expected["sha256"]:
            raise ValueError(f"{name}: SHA-256 {digest}, ожидался {expected['sha256']}")

    for name, scores in (("candidate8", raw8), ("s989", ez)):
        ranked = to_unique_ranks(scores, f1, item, feeds)
        write(name, ranked)
    del raw8, ez, f1, ranked, scores

    members = np.empty((9, len(key)), dtype=np.float64)
    for index in range(len(members)):
        members[index] = wzp(load(f"h3_{index + 1}"), feeds)
    mean = members.mean(axis=0).astype(np.float32)
    del members
    write("h3", mean)
    log(f"peak working set: {peak_mb()} MiB")


if __name__ == "__main__":
    main()
