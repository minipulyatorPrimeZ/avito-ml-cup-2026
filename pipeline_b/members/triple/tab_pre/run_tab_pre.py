"""PRE (512 train shards x 12 epochs, KD to teacher v3) of one TAB student on the stock TAB table.

Pipeline B cleanup of Gleb's runner `full_pre.py` (T56 package, D:/avito/t56v3/code/full_pre.py, SHA 13f863302715).
Differences from the source, all deliberate:
  * no T56 input mask: all 74 live table features of the manifest (48 intra-feed + 26 corpus) are fed, as in
    TAB23 / TAB29 / TAB53n; the 30 val/test period features stay zero (value and indicator) on PRE;
  * seed and table encoding are arguments (TAB53n: seed 53, TAB23: seed 23, TAB29: seed 29);
  * paths come from AVITO_* environment variables with relative defaults instead of explicit drive paths;
  * the T56 profile file PROPOSED_512x12.json and its order pin are not used.
The original TAB53n launcher (/workspace/tabpre_full/execution/package on the rented server) was not found; this
runner reproduces its documented contract (native D-student v3 + tabpre_runtime.install_pre), not its bytes.

Environment (all optional, relative defaults):
  AVITO_DATA      unpacked competition.zip with train/ val/ test/            (default: data)
  AVITO_CACHE     avito-code cache: train/v0, val/v1, test/v1                 (default: cache)
  AVITO_FEATS     features root                                               (default: feats)
  AVITO_TAB_SHARE dir with table/ and candidates/ of the stock TAB table      (default: $AVITO_FEATS/tab)
  AVITO_TEACHER   teacher v3 labels: MANIFEST.json + train/*.npz              (default: $AVITO_FEATS/teacher_v3)
  AVITO_A2NORM    dir with P0F_s42.pt (104-feature train normalisation)       (default: $AVITO_FEATS/a2norm126)
  AVITO_RELEASE   dir with split_manifest_val_a2.parquet, lastval_mask.parquet (default: $AVITO_FEATS/release)
  AVITO_RUNS      outputs: <runs>/tab_pre_s<seed>/{out,ckpt}                  (default: runs)
"""
import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent


def env_path(name, default):
    return Path(os.environ.get(name, str(default))).resolve()


FEATS = env_path("AVITO_FEATS", "feats")
os.environ.setdefault("AVITO_RELEASE", str(FEATS / "release"))
from verify_inputs import PINS, verify_release, sha, need  # noqa: E402  (reads AVITO_RELEASE)


def paths():
    return dict(
        data=env_path("AVITO_DATA", "data"),
        cache=env_path("AVITO_CACHE", "cache"),
        share=env_path("AVITO_TAB_SHARE", FEATS / "tab"),
        teacher=env_path("AVITO_TEACHER", FEATS / "teacher_v3"),
        a2norm=env_path("AVITO_A2NORM", FEATS / "a2norm126"),
        release=env_path("AVITO_RELEASE", FEATS / "release"),
        runs=env_path("AVITO_RUNS", "runs"),
    )


def check_matrix(np, frame, matrix, names, live):
    width = len(names)
    off = [i for i, feature in enumerate(names) if feature not in live]
    need(matrix.shape == (len(frame), 2 * width) and matrix.dtype == np.float32, "Wrong packed shape")
    need(not np.any(matrix[:, off]) and not np.any(matrix[:, [width + i for i in off]]),
         "Inactive value or missing-indicator channel is nonzero")
    for feature in live:
        index = names.index(feature)
        finite = np.isfinite(frame[feature].to_numpy())
        need(np.array_equal(matrix[:, width + index], ~finite), f"Bad missing flag: {feature}")


def configure(p, encoding, skip_pins):
    if not skip_pins:
        for path, expected in PINS.items():
            need(sha(p["share"] / path) == expected, f"Unpinned input: {path} (use --skip-pins for a rebuilt table)")
    verify_release(p["data"])
    mounts = {
        "S26_FULL_TRAIN_20261115": p["data"] / "train",
        "S26_FULL_VAL_20261112": p["data"] / "val",
        "S26_FULL_TEST_20261112": p["data"] / "test",
        "A2NORM126": p["a2norm"],
        "A2SPLIT": p["release"],
        "GLEB_DISTILL_TEACHER_V3": p["teacher"],
    }
    # The native package reads its inputs through these variable names (kept as is, see README).
    os.environ.update({"GPUHUB_DATA_" + name: str(path) for name, path in mounts.items()})
    os.environ.update(AVITO_TAB_TABLE=str(p["share"] / "table"), AVITO_CACHE=str(p["cache"]),
                      AVITO_TAB_ENCODING=encoding, TABPRE_ENABLED="1", T3_MODE="long16",
                      T3_NO_F="0", T3_TRAIN_DATASET="s26_full_train_20261115")
    sys.path.insert(0, str(ROOT / "native"))
    import runtime as rt
    import tabpre_runtime as tab

    need(tab.NUMERIC == (encoding == "TAB53n"), "Wrong TAB encoding")
    manifest, _ = tab.file_data()
    need(len(manifest["features"]) == 104, "Feature order differs")
    tab.install_pre(rt)
    return rt, tab, manifest


def probe(rt, tab, manifest, seed):
    """CPU check: first train/val/test shard through the table hook, no CUDA."""
    from types import SimpleNamespace
    import json
    import numpy as np

    recipe = rt.runtime_recipe(teacher="v3", epochs=12, shard_order="seed",
                               kd=rt.KDConfig(tau=2.0, alpha=0.5))
    recipe["seed"] = seed
    inputs = rt.prepare_inputs(recipe)
    norm, features = inputs["norm"], inputs["feats"]
    live = set(manifest["train_live"])
    checks = []
    for split in ("train", "val", "test"):
        path = inputs["files"][0] if split == "train" else rt.data.part_files(inputs["splits"][split])[0]
        raw = rt.pl.read_parquet(path, columns=["feed_id", "item_id"] + (["timestamp"] if tab.NUMERIC else []),
                                 parallel="none")
        if split != "train":
            raw = raw.sort("feed_id")
        ds = SimpleNamespace(raw=raw, feats=features)
        frame = (tab.train_frame(rt, path, ds, manifest) if split == "train"
                 else tab.snapshot_frame(rt, path, ds, split, manifest))
        tab.put_matrix(ds, frame, norm["mean"], norm["std"], live)
        check_matrix(np, frame, ds.tabpre_values, features, live)
        checks.append(dict(split=split, shard=path.name, candidates=len(frame),
                           packed_channels=ds.tabpre_values.shape[1]))
    print(json.dumps(dict(passed=True, cpu_only=True, seed=seed, train_shards=len(inputs["files"]),
                          live_features=len(live), checks=checks), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="53 = TAB53n, 23 = TAB23, 29 = TAB29")
    parser.add_argument("--encoding", choices=("TAB53n", "TAB53z"), default="TAB53n")
    parser.add_argument("--train", action="store_true", help="run PRE on CUDA; without it only the CPU probe")
    parser.add_argument("--skip-pins", action="store_true",
                        help="do not compare the table with the historical SHA pins (rebuilt table)")
    parser.add_argument("--limit-hours", type=float, default=36.0)
    parser.add_argument("--reserve-hours", type=float, default=2.0)
    args = parser.parse_args()
    p = paths()
    rt, tab, manifest = configure(p, args.encoding, args.skip_pins)
    if not args.train:
        return probe(rt, tab, manifest, args.seed)
    run = p["runs"] / f"tab_pre_s{args.seed}"
    output, checkpoints = run / "out", run / "ckpt"
    for target in (output, checkpoints):
        parent = next(q for q in (target, *target.parents) if q.is_dir())
        if shutil.disk_usage(parent).free < 31 * 2**30:
            raise OSError(f"{target}: need 30 GiB free after reserving 1 GiB for run files")
    os.environ.update(GPUHUB_OUT=str(output), GPUHUB_CKPT=str(checkpoints))
    import run_distill
    sys.argv = ["run_distill.py", "--seed", str(args.seed), "--teacher", "v3", "--shard-order", "seed",
                "--epochs", "12", "--kd-tau", "2", "--kd-alpha", "0.5", "--kd-student-znorm", "0",
                "--kd-mode", "kl", "--limit-hours", str(args.limit_hours), "--reserve-hours", str(args.reserve_hours)]
    raise SystemExit(run_distill.main())


if __name__ == "__main__":
    main()
