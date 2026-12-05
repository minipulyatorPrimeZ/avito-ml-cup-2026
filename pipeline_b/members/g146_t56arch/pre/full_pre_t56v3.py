"""Proposed T56-mask 512x12 PRE on immutable stock TAB inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from verify_inputs import PINS, verify_release, sha, need

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "PROPOSED_512x12.json"


def check_matrix(np, frame, matrix, names, live):
    width = len(names)
    off = [i for i, feature in enumerate(names) if feature not in live]
    need(matrix.shape == (len(frame), 208) and matrix.dtype == np.float32, "Wrong packed shape")
    need(not np.any(matrix[:, off]) and not np.any(matrix[:, [width + i for i in off]]),
         "Masked value or missing-indicator channel is nonzero")
    for feature in live:
        index = names.index(feature)
        finite = np.isfinite(frame[feature].to_numpy())
        need(np.array_equal(matrix[:, width + index], ~finite), f"Bad missing flag: {feature}")


def configure(args):
    profile = json.loads(RECIPE.read_bytes())
    need((ROOT / "ENCODING").read_text().strip() == profile["table_encoding"] == "TAB53z",
         "Encoding must preserve the stock missing indicators")
    for path, expected in PINS.items():
        need(sha(args.share_root / path) == expected, f"Unpinned input: {path}")
    verify_release(args.data_root)
    mounts = {
        "S26_FULL_TRAIN_20261115": args.data_root / "train",
        "S26_FULL_VAL_20261112": args.data_root / "val",
        "S26_FULL_TEST_20261112": args.data_root / "test",
        "A2NORM126": args.a2norm_root,
        "A2SPLIT": ROOT / "release",
        "GLEB_DISTILL_TEACHER_V3": args.teacher_root,
    }
    os.environ.update({"GPUHUB_DATA_" + name: str(path) for name, path in mounts.items()})
    os.environ.update(TAB38_TABLE=str(args.share_root / "table"), TAB38_V0=str(args.cache_root / "train/v0"),
                      TAB38_V1=str(args.v1_cache_root), TABPRE_ENABLED="1", T3_MODE="long16",
                      T3_NO_F="0", T3_TRAIN_DATASET="s26_full_train_20261115")
    sys.path.insert(0, str(ROOT / "native"))
    import runtime as rt
    import tabpre_runtime as tab

    native_put = tab.put_matrix
    manifest, _ = tab.file_data()
    features = manifest["features"]
    live = frozenset(profile["pre_live_corpus"])
    need(not tab.NUMERIC, "Wrong TAB encoding")
    need(features == profile["features"] and len(features) == 104, "Feature order differs")
    need(len(live) == 26 and live == set(manifest["train_live"]) - set(profile["pre_masked_intrafeed"]),
         "Wrong T56 PRE corpus")
    need(manifest["unavailable_pre"] == profile["unavailable_period"], "Wrong PRE period channels")

    def put_matrix(ds, frame, mean, std, active):
        # This hook is used by PRE and zero-shot; the stock K1 loader has no PRE input mask.
        return native_put(ds, frame, mean, std, set(active) & live)

    tab.put_matrix = put_matrix
    tab.install_pre(rt)
    prepare = rt.prepare_inputs

    def prepare_inputs(recipe):
        inputs = prepare(recipe)
        inputs["data_fingerprint"] += (
            ":T56-stock:" + sha(RECIPE) + ":" + sha(Path(__file__)) + ":" +
            sha(args.share_root / "candidates/COMPLETE.json")
        )
        inputs["format"] = "T56 stock TAB53z; 104 features, 26 live in PRE and zero-shot"
        return inputs

    rt.prepare_inputs = prepare_inputs
    return rt, tab, profile, live


def probe(rt, tab, profile, live):
    from types import SimpleNamespace
    import numpy as np

    recipe = rt.runtime_recipe(teacher="v3", teacher_manifest_sha256="5c752e183e5df136c3a2b703d1c0bf5807308c280faa491e9324332eb1092e1f", epochs=12, shard_order="seed",
                               kd=rt.KDConfig(tau=2.0, alpha=0.5))
    recipe["seed"] = 53
    inputs = rt.prepare_inputs(recipe)
    manifest = inputs["tabpre_manifest"]
    norm = inputs["norm"]
    features = inputs["feats"]
    orders = rt.epoch_shard_orders(len(inputs["files"]), 12, 53, "seed")
    order_sha = hashlib.sha256(json.dumps(orders, separators=(",", ":")).encode()).hexdigest()
    need(order_sha == profile["epoch_order_sha256"], "Native order changed")
    checks = []
    for split in ("train", "val", "test"):
        path = inputs["files"][0] if split == "train" else rt.data.part_files(inputs["splits"][split])[0]
        raw = rt.pl.read_parquet(path, columns=["feed_id", "item_id"], parallel="none")
        if split != "train":
            raw = raw.sort("feed_id")
        ds = SimpleNamespace(raw=raw, feats=features)
        frame = (tab.train_frame(rt, path, ds, manifest) if split == "train"
                 else tab.snapshot_frame(rt, path, ds, split, manifest))
        tab.put_matrix(ds, frame, norm["mean"], norm["std"], manifest["train_live"])
        check_matrix(np, frame, ds.tabpre_values, features, live)
        checks.append(dict(split=split, shard=path.name, candidates=len(frame),
                           packed_channels=ds.tabpre_values.shape[1],
                           masked_value_and_missing_channels=2 * (len(features) - len(live))))
    print(json.dumps(dict(passed=True, cpu_only=True, train_shards=len(inputs["files"]),
                          order_sha256=order_sha, checks=checks), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "cache-root", "share-root", "teacher-root", "v1-cache-root", "a2norm-root"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--limit-hours", type=float, default=36.0)
    parser.add_argument("--reserve-hours", type=float, default=2.0)
    args = parser.parse_args()
    rt, tab, profile, live = configure(args)
    if not args.train:
        return probe(rt, tab, profile, live)
    if args.output is None or args.checkpoints is None:
        parser.error("--train requires --output and --checkpoints")
    # Use separate fresh paths, or the matching T56 paths on resume.
    for target in (args.output, args.checkpoints):
        parent = next(p for p in (target.resolve(), *target.resolve().parents) if p.is_dir())
        if shutil.disk_usage(parent).free < 31 * 2**30:
            raise OSError(f"{target}: need 30 GiB free after reserving 1 GiB for run files")
    os.environ.update(GPUHUB_OUT=str(args.output.resolve()), GPUHUB_CKPT=str(args.checkpoints.resolve()))
    import run_distill
    sys.argv = ["run_distill.py", "--seed", "53", "--teacher", "v3", "--shard-order", "seed",
                "--epochs", "12", "--teacher-manifest-sha256", "5c752e183e5df136c3a2b703d1c0bf5807308c280faa491e9324332eb1092e1f", "--kd-tau", "2", "--kd-alpha", "0.5", "--kd-student-znorm", "0",
                "--kd-mode", "kl", "--limit-hours", str(args.limit_hours), "--reserve-hours", str(args.reserve_hours)]
    raise SystemExit(run_distill.main())


if __name__ == "__main__":
    main()
