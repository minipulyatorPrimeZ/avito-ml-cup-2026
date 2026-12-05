"""Create a hashed input ZIP for pkg4070_k1 from the frozen input base and ready sidecars.

Pipeline B: copied as is from Gleb's K1 queue (only this docstring changed). compact_checkpoint() converts an EMA
checkpoint (native snapshot: ema_key="state_dict") into the weights-only K1 format. Profiles cover D29/D23 and the
TAB53n e4/e8 snapshot pairs; the profile of the TAB53n e12 package used by pkg4070_tab42 was not found.
"""
import os
for env in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import polars as pl

D29 = "e971f9a420cdfc6351575c4bafec23f47ce5ef8400d7dcacac3e72d64c6b0662"
D23 = "1ed6bab6e4722725247afea4cd57889cc9e7760c90e93bc59142275f32cd4d15"
KEYS = ["feed_id", "cand_idx", "item_id"]
D29_REFERENCE = 0.390105854854


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def private_parts(ml, base, source):
    dest = source / "private"
    dest.mkdir(exist_ok=True)
    with np.load(ml / "results/gleb/private_period/table_PRIVATE_SIM.npz") as replay:
        frame = pl.DataFrame({key: replay[key] for key in replay.files})
    if frame.select("feed_id", "item_id").n_unique() != len(frame):
        raise ValueError("PRIVATE_SIM candidate keys are duplicated")
    for path in sorted((base / "cache/val/v1").glob("*.parquet")):
        keys = pl.read_parquet(path, columns=KEYS).sort(*KEYS)
        cast = frame.cast({k: keys.schema[k] for k in ("feed_id", "item_id")})
        shard = keys.join(cast, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")
        if sum(shard.null_count().row(0)):
            raise ValueError(f"PRIVATE_SIM coverage differs on {path.name}")
        shard.write_parquet(dest / path.name)


def cohort(name, checkpoint, pre_seed, ft_seed, arms, **options):
    return dict(name=name, checkpoint=checkpoint, pre_seed=pre_seed, ft_seed=ft_seed, epoch=12,
                arms=arms, **options)


def compact_checkpoint(path, dest, epoch, ema_key):
    # Trusted, hash-pinned source. Keep only tensors and built-in metadata types
    # so the worker can use the weights-only loader on Windows.
    import torch
    torch.set_num_threads(1)
    payload = torch.load(path, map_location="cpu", weights_only=False)

    def plain(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value

    keys = ("a2_arm", "files", "features", "nn_options", "a2_normalization", "a2_manifest_sha256")
    result = {key: plain(payload[key]) for key in keys}
    if "epochs" in payload and payload["epochs"] != epoch:
        raise ValueError(f"Checkpoint epoch differs: {path.name}")
    result.update(epochs=epoch, ema=payload[ema_key])
    torch.save(result, dest)


def bundle(ml, source, output, profile):
    base = ml / "pkg_4070/smoke/inputs"
    base_manifest = json.loads((base / "MANIFEST.json").read_text())
    manifest = {field: base_manifest[field] for field in ("raw", "embeddings", "splits")}
    manifest["profile"] = profile
    files = {name: base / name for name in base_manifest["files"]
             if name.startswith("cache/") or name.endswith(".parquet") and "/" not in name}
    expected = {name: base_manifest["files"][name] for name in files}
    if profile in ("period", "baskets"):
        files["D29_epoch12.pt"] = base / "D29_epoch12.pt"
        expected["D29_epoch12.pt"] = D29
        files.update({name: base / name for name in base_manifest["files"] if name.startswith("columns/")})
        expected.update({name: digest for name, digest in base_manifest["files"].items() if name.startswith("columns/")})
    if profile == "period":
        manifest["cohorts"] = [cohort("D29_K1s3", "D29_epoch12.pt", 29, 3, ["K", "P", "D", "ZH"],
                                      reference=D29_REFERENCE)]
        manifest["private_sim"] = True
        private_parts(ml, base, source)
        for split in ("val", "test"):
            for path in (base / "cache" / split / "v1").glob("*.parquet"):
                for folder in ([f"direction/{split}", "private"] if split == "val" else [f"direction/{split}"]):
                    files[f"{folder}/{path.name}"] = source / folder / path.name
    elif profile == "baskets":
        files["D23_epoch12.pt"] = source / "D23_epoch12.pt"
        expected["D23_epoch12.pt"] = D23
        manifest["cohorts"] = [cohort("D23_K1s3", "D23_epoch12.pt", 23, 3, ["K", "Z", "H", "P"], zero="D23"),
                                cohort("D29_K1s7", "D29_epoch12.pt", 29, 7, ["K", "Z", "H", "P"],
                                       zero="D29", reference=0.389520)]
    elif re.fullmatch(r"snapshot-e0[48]", profile):
        meta = json.loads((source / "SNAPSHOT.json").read_text())
        if profile != f"snapshot-e{meta['epoch']:02}":
            raise ValueError("Snapshot epoch differs")
        manifest["cohorts"] = []
        for arm, role in (("K", "control"), ("T", "tab53n")):
            name = f"{role}.pt"
            files[name] = source / name
            expected[name] = meta["sha256"][role]
            entry = cohort(f"E{meta['epoch']:02}_{role}", name, 53, 3, [arm], ema_key="state_dict")
            entry.update(epoch=meta["epoch"], pairing="snapshot", **meta.get(role, {}))
            manifest["cohorts"].append(entry)
    else:
        raise ValueError(f"Unknown profile {profile}")
    source_digests = {name: sha(path) for name, path in files.items()}
    for name, expected_digest in expected.items():
        if source_digests[name] != expected_digest:
            raise ValueError(f"Input SHA-256 differs: {name}")
    manifest["source_checkpoints"] = {}
    compact = output.parent / "weights" / profile
    compact.mkdir(parents=True, exist_ok=True)
    for item in manifest["cohorts"]:
        name = item["checkpoint"]
        if name in manifest["source_checkpoints"]:
            continue
        manifest["source_checkpoints"][name] = source_digests[name]
        compact_checkpoint(files[name], compact / name, item["epoch"], item.pop("ema_key", "ema"))
        files[name] = compact / name
    manifest["files"] = {name: sha(path) for name, path in files.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        if (member := archive.testzip()) is not None:
            raise ValueError(f"ZIP CRC differs: {member}")
    temporary.replace(output)
    print(json.dumps(dict(profile=profile, asset=output.name, bytes=output.stat().st_size, sha256=sha(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ml", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("profile")
    args = parser.parse_args()
    bundle(args.ml, args.source, args.output, args.profile)
