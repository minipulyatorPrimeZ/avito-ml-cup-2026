"""Colab Blackwell (RTX PRO 6000 / SM120) wrapper for the `tab_gen2_v4_v100` trainer in this folder (`TAB-v2`).

Addresses all Blackwell / Colab operational requirements:
1. Prevents the silent `--preset v100_full --dtype auto -> FP32` fallback by passing explicit
   `--model tab_v2 --preset v100_full --dtype bf16 --batch-feeds 64 --lr 0.003
    --max-rss-gib 140 --num-threads 16 --teacher-weight 0`.
2. Places the disk-backed `corpus_history_store_v3` cache (128 partitions) on `/dev/shm` when
   at least 85 GiB is free, falling back cleanly to `AVITO_WORK / "tab_gen2_v4_work"`
   otherwise, and deletes temporary caches after export verification.
3. Resolves `AVITO_PATHS` / `AVITO_DATA` / `AVITO_FEATS` (flat = AVITO_FEATS/flat). When raw
   `competition/{train,val,test}/impressions/*.parquet` shards were pruned by Colab `ensure_prep`,
   losslessly reconstructs 512 interleaved train shards (`fidx % 512`, keeping all 14 days in
   shard 0 for PLR quantile fitting) + val/test shards from `artifacts/data/flat/` and links the
   existing `item_embeddings/data.memmap` without copying.
4. Verifies `SHA256SUMS.txt` of this folder, enforces zero-leak g148 exports
   (`Int32/Int32/Float32`, exact 1:1 key order parity with `flat`, 0 NaN/Inf/dups/const_feeds/ties),
   and stages `<member>__trainonly__{val,test}.parquet`, `train_cutoff_receipt.json`, `report.json`,
   and `SHA256SUMS.txt` into `AVITO_RUNS/tab_gen2_v4` (or --out-dir).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
SHM_ROOT = Path("/dev/shm")
MIN_SHM_FREE_GIB = 85.0
CANONICAL_TRAIN_SHARDS = 512
CANONICAL_VAL_SHARDS = 64
CANONICAL_TEST_SHARDS = 64
EVAL_FEEDS_COUNT = 10_791
EVAL_FEEDS_SHA256 = "6a7f977be4ecc5072381802a2765cf2933081a6dcb2241b4262001748b672c9d"


def _log(msg: str) -> None:
    print(f"[tab-gen2-v4-blackwell] {msg}", flush=True)


def _sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(chunk_bytes):
            h.update(buf)
    return h.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _ensure_deps(skip_pip: bool) -> tuple[Any, Any, Any, Any]:
    mods = []
    for name, pkg_spec in (("torch", "torch"), ("numpy", "numpy"), ("polars", "polars"), ("pyarrow", "pyarrow")):
        try:
            mods.append(importlib.import_module(name))
        except ImportError:
            if skip_pip:
                raise
            env = dict(os.environ)
            uv = shutil.which("uv")
            cmds = []
            if uv:
                cmds.append([uv, "pip", "install", "-q", "--python", sys.executable, pkg_spec])
            cmds.append([sys.executable, "-m", "pip", "install", "-q", pkg_spec])
            installed = False
            for cmd in cmds:
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                if res.returncode == 0:
                    importlib.invalidate_caches()
                    installed = True
                    break
            if not installed:
                raise RuntimeError(f"Failed to install dependency {pkg_spec!r} into {sys.executable}")
            mods.append(importlib.import_module(name))
    return tuple(mods)  # type: ignore[return-value]


def _locate_repo_root(handoff_dir: Path | None = None) -> Path:
    if handoff_dir is not None and (handoff_dir / "train_gpu_handoff.py").is_file():
        return handoff_dir.resolve().parents[2]
    for anc in Path(__file__).resolve().parents:
        if (anc / "mark" / "packages" / "tab_gen2_v4_v100" / "train_gpu_handoff.py").is_file():
            return anc
    raise FileNotFoundError("Could not locate repo root containing mark/packages/tab_gen2_v4_v100")


def verify_handoff_package(handoff_dir: Path) -> dict[str, str]:
    """Verify every file listed in `tab_gen2_v4_v100/SHA256SUMS.txt` before execution."""
    sums_path = handoff_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing handoff checksums: {sums_path}")
    verified: dict[str, str] = {}
    root = handoff_dir.resolve()
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {raw!r}")
        expected_sha, rel_name = parts[0].lower(), parts[1].lstrip("*").strip()
        target = (handoff_dir / rel_name).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise FileNotFoundError(f"Missing handoff package file {rel_name!r} at {target}")
        raw_bytes = target.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if actual_sha != expected_sha and b"\r\n" in raw_bytes:
            lf_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest().lower()
            if lf_sha == expected_sha:
                actual_sha = lf_sha
        if actual_sha != expected_sha:
            raise ValueError(f"Checksum mismatch for {target}: expected {expected_sha}, got {actual_sha}")
        verified[rel_name] = actual_sha
    if "train_gpu_handoff.py" not in verified or "eval_feeds_10791.txt" not in verified:
        raise ValueError(f"Incomplete handoff SHA256SUMS.txt in {handoff_dir}: {sorted(verified)}")
    if verified["eval_feeds_10791.txt"] != EVAL_FEEDS_SHA256:
        raise ValueError(f"Pinned eval_feeds_10791.txt checksum mismatch: {verified['eval_feeds_10791.txt']}")
    return verified


def resolve_data_paths(
    *,
    flat_dir: Path | None = None,
    competition_root: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Resolve `flat_dir` and `competition_root` from CLI, `AVITO_PATHS`, `AVITO_DATA` and `AVITO_FEATS`."""
    ev = os.environ if env is None else env
    resolved: dict[str, Path] = {}

    avito_paths_env = (ev.get("AVITO_PATHS") or "").strip()
    if avito_paths_env and Path(avito_paths_env).is_file():
        cfg_file = Path(avito_paths_env).resolve()
        table = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        root = (cfg_file.parent / str(table.get("root", "."))).resolve()
        data_cfg = table.get("data") or {}
        if "flat" in data_cfg:
            resolved["flat_dir"] = (root / str(data_cfg["flat"])).resolve()
        if "competition" in data_cfg:
            resolved["competition_root"] = (root / str(data_cfg["competition"])).resolve()

    data_env = (ev.get("AVITO_DATA") or "").strip()
    if data_env:
        resolved.setdefault("competition_root", Path(data_env).resolve())
    feats_env = (ev.get("AVITO_FEATS") or "").strip()
    if feats_env:
        resolved.setdefault("flat_dir", Path(feats_env).resolve() / "flat")

    if flat_dir is not None:
        resolved["flat_dir"] = Path(flat_dir).resolve()
    if competition_root is not None:
        resolved["competition_root"] = Path(competition_root).resolve()
    return resolved


def select_corpus_cache_dir(
    local_work: Path,
    job_id: str,
    *,
    shm_root: Path = SHM_ROOT,
    min_free_gib: float = MIN_SHM_FREE_GIB,
) -> tuple[Path, dict[str, Any]]:
    """Select `/dev/shm` when free space >= `min_free_gib`, otherwise fallback to `local_work`."""
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id or f"pid_{os.getpid()}")
    fallback_dir = (local_work / "corpus_cache").resolve()
    info: dict[str, Any] = {
        "shm_root": str(shm_root),
        "min_free_gib": float(min_free_gib),
        "used_shm": False,
        "shm_free_gib": None,
        "shm_total_gib": None,
        "fallback_reason": None,
    }
    try:
        if shm_root.is_dir():
            usage = shutil.disk_usage(shm_root)
            free_gib = usage.free / float(1024 ** 3)
            total_gib = usage.total / float(1024 ** 3)
            info["shm_free_gib"] = round(free_gib, 3)
            info["shm_total_gib"] = round(total_gib, 3)
            if free_gib >= float(min_free_gib):
                cand = (shm_root / f"tab_gen2_v4_corpus_{safe_id}").resolve()
                cand.mkdir(parents=True, exist_ok=True)
                probe = cand / f".write_probe_{os.getpid()}"
                probe.write_bytes(b"ok")
                probe.unlink()
                info["used_shm"] = True
                info["chosen_dir"] = str(cand)
                return cand, info
            info["fallback_reason"] = f"shm free {free_gib:.2f} GiB < {min_free_gib:.1f} GiB"
        else:
            info["fallback_reason"] = f"{shm_root} unavailable"
    except OSError as exc:
        info["fallback_reason"] = f"shm probe failed: {exc}"

    fallback_dir.mkdir(parents=True, exist_ok=True)
    info["chosen_dir"] = str(fallback_dir)
    return fallback_dir, info


def _has_existing_raw_impressions(root: Path | None, *, require_512_train: bool = True) -> bool:
    if root is None or not root.is_dir():
        return False
    for split in ("train", "val", "test"):
        imp = root / split / "impressions"
        if not imp.is_dir():
            return False
        shards = sorted(imp.glob("*.parquet"))
        if not shards:
            return False
        if split == "train" and require_512_train and len(shards) != CANONICAL_TRAIN_SHARDS:
            return False
    return True


def _link_or_copy_item_embeddings(src_split_dir: Path, dst_split_dir: Path) -> bool:
    src_emb = src_split_dir / "item_embeddings"
    if not (src_emb / "data.memmap").is_file() or not (src_emb / "data.meta").is_file():
        return False
    dst_emb = dst_split_dir / "item_embeddings"
    if dst_emb.is_symlink():
        if dst_emb.resolve() == src_emb.resolve():
            return True
        dst_emb.unlink()
    elif dst_emb.exists():
        if (dst_emb / "data.memmap").is_file() and (dst_emb / "data.meta").is_file():
            return True
        shutil.rmtree(dst_emb)
    try:
        os.symlink(src_emb.resolve(), dst_emb, target_is_directory=True)
        return True
    except OSError:
        dst_emb.mkdir(parents=True, exist_ok=True)
        for fname in ("data.memmap", "data.meta"):
            src_f = src_emb / fname
            dst_f = dst_emb / fname
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copyfile(src_f, dst_f)
        return True


def _unlink_tree_safely(root: Path) -> None:
    """Remove temporary reconstructed directories without deleting symlink targets (`item_embeddings`)."""
    if not root.exists() and not root.is_symlink():
        return
    if root.is_symlink():
        root.unlink()
        return
    for item in list(root.iterdir()):
        if item.is_symlink():
            item.unlink()
        elif item.is_dir():
            _unlink_tree_safely(item)
        else:
            item.unlink(missing_ok=True)
    root.rmdir()


def _max_usable_writer_batch(n_shards: int) -> int:
    if sys.platform != "win32":
        try:
            import resource  # noqa: PLC0415

            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = n_shards + 64
            if soft < target and (hard == resource.RLIM_INFINITY or hard >= target):
                resource.setrlimit(resource.RLIMIT_NOFILE, (min(target, hard) if hard != resource.RLIM_INFINITY else target, hard))
                soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft >= n_shards + 64:
                return n_shards
            return max(16, min(n_shards, soft - 64))
        except Exception:
            pass
    return min(n_shards, 64)


def _gather_contiguous_slices(arr: np.ndarray, starts: np.ndarray, lengths: np.ndarray, total_out: int) -> np.ndarray:
    """Fast vectorized segment gather from contiguous flat slice without Python feed loops."""
    if total_out == 0:
        return arr[:0]
    new_offsets = np.empty(lengths.size, dtype=np.int64)
    new_offsets[0] = 0
    if lengths.size > 1:
        np.cumsum(lengths[:-1], out=new_offsets[1:])
    idx = np.repeat(starts - new_offsets, lengths) + np.arange(total_out, dtype=np.int64)
    return arr[idx]


def rebuild_s26_compat_split_from_flat(
    split: str,
    flat_split_dir: Path,
    out_split_dir: Path,
    *,
    n_shards: int,
    chunk_feeds: int = 400_000,
    compression: str = "snappy",
) -> dict[str, Any]:
    """Losslessly convert `flat/<split>` arrays into `out_split_dir/impressions/part-*.parquet`."""
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    feeds_df = pl.read_parquet(flat_split_dir / "feeds.parquet")
    n_feeds = feeds_df.height
    if n_feeds == 0:
        raise ValueError(f"Flat split {split!r} at {flat_split_dir} has 0 feeds")

    eff_shards = min(max(1, int(n_shards)), n_feeds)
    imp_dir = out_split_dir / "impressions"
    imp_dir.mkdir(parents=True, exist_ok=True)
    for old_pq in imp_dir.glob("*.parquet"):
        old_pq.unlink()

    user_emb_mm = np.load(flat_split_dir / "user_emb.npy", mmap_mode="r")
    cand_arrays = {
        "item_id": np.load(flat_split_dir / "cand_item_id.npy", mmap_mode="r"),
        "category_id": np.load(flat_split_dir / "cand_category_id.npy", mmap_mode="r"),
        "f1": np.load(flat_split_dir / "cand_f1.npy", mmap_mode="r"),
        "f2": np.load(flat_split_dir / "cand_f2.npy", mmap_mode="r"),
        "f3": np.load(flat_split_dir / "cand_f3.npy", mmap_mode="r"),
        "f4": np.load(flat_split_dir / "cand_f4.npy", mmap_mode="r"),
        "f5": np.load(flat_split_dir / "cand_f5.npy", mmap_mode="r"),
        "item_id__embedding_idx": np.load(flat_split_dir / "cand_emb_idx.npy", mmap_mode="r"),
    }
    if split != "test":
        for opt_col, flat_name in (("pos", "cand_pos.npy"), ("target", "cand_target.npy")):
            opt_p = flat_split_dir / flat_name
            if opt_p.is_file():
                cand_arrays[opt_col] = np.load(opt_p, mmap_mode="r")

    hist_arrays = {
        "history__item_id": np.load(flat_split_dir / "hist_item_id.npy", mmap_mode="r"),
        "history__category_id": np.load(flat_split_dir / "hist_category_id.npy", mmap_mode="r"),
        "history__event_type": np.load(flat_split_dir / "hist_event_type.npy", mmap_mode="r"),
        "history__event_source": np.load(flat_split_dir / "hist_event_source.npy", mmap_mode="r"),
        "history__item_id__embedding_idx": np.load(flat_split_dir / "hist_emb_idx.npy", mmap_mode="r"),
    }

    feed_id_all = feeds_df["feed_id"].to_numpy()
    ts_all = feeds_df["timestamp"].to_numpy()
    uid_all = feeds_df["user_id"].to_numpy()
    m_all = feeds_df["M"].to_numpy().astype(np.int64)
    h_all = feeds_df["H"].to_numpy().astype(np.int64)
    cand_off_all = feeds_df["cand_off"].to_numpy().astype(np.int64)
    hist_off_all = feeds_df["hist_off"].to_numpy().astype(np.int64)

    schema_fields = [
        pa.field("feed_id", pa.from_numpy_dtype(feed_id_all.dtype)),
        pa.field("timestamp", pa.from_numpy_dtype(ts_all.dtype)),
        pa.field("user_id", pa.from_numpy_dtype(uid_all.dtype)),
        pa.field("user_embedding", pa.list_(pa.int8(), 128)),
    ]
    for col_name, arr in cand_arrays.items():
        schema_fields.append(pa.field(col_name, pa.list_(pa.from_numpy_dtype(arr.dtype))))
    for col_name, arr in hist_arrays.items():
        schema_fields.append(pa.field(col_name, pa.list_(pa.from_numpy_dtype(arr.dtype))))
    arrow_schema = pa.schema(schema_fields)

    writer_batch = _max_usable_writer_batch(eff_shards)
    shard_paths = [imp_dir / f"part-{sid:05d}.parquet" for sid in range(eff_shards)]
    tmp_paths = [imp_dir / f".part-{sid:05d}.parquet.tmp.{os.getpid()}" for sid in range(eff_shards)]

    for shard_start in range(0, eff_shards, writer_batch):
        shard_end = min(eff_shards, shard_start + writer_batch)
        with ExitStack() as stack:
            writers = {
                sid: stack.enter_context(pq.ParquetWriter(tmp_paths[sid], arrow_schema, compression=compression))
                for sid in range(shard_start, shard_end)
            }
            for f0 in range(0, n_feeds, max(1, int(chunk_feeds))):
                f1 = min(n_feeds, f0 + max(1, int(chunk_feeds)))
                fidx_chunk = np.arange(f0, f1, dtype=np.int64)
                # Interleave `fidx % eff_shards` across all shards so every shard spans all days.
                chunk_sids = fidx_chunk % eff_shards
                in_batch = (chunk_sids >= shard_start) & (chunk_sids < shard_end)
                if not in_batch.any():
                    continue
                sel_pos = np.flatnonzero(in_batch)
                sel_sids = chunk_sids[sel_pos]
                order_in_sel = np.argsort(sel_sids, kind="stable")
                sorted_global_feeds = fidx_chunk[sel_pos[order_in_sel]]
                sorted_sids = sel_sids[order_in_sel]

                m_ord = m_all[sorted_global_feeds]
                h_ord = h_all[sorted_global_feeds]
                c_starts = cand_off_all[sorted_global_feeds]
                h_starts = hist_off_all[sorted_global_feeds]

                # Materialize contiguous slice bounds matching this feed range to avoid random mmap page faults.
                f_min, f_max = int(f0), int(f1)
                c0 = int(cand_off_all[f_min])
                c1 = int(cand_off_all[f_max - 1] + m_all[f_max - 1])
                h0 = int(hist_off_all[f_min])
                h1 = int(hist_off_all[f_max - 1] + h_all[f_max - 1])

                c_local_starts = c_starts - c0
                h_local_starts = h_starts - h0
                total_c = int(m_ord.sum())
                total_h = int(h_ord.sum())

                # Compute gather indices within contiguous slice `[c0:c1]` and `[h0:h1]`.
                new_c_off_full = np.empty(sorted_global_feeds.size + 1, dtype=np.int64)
                new_c_off_full[0] = 0
                np.cumsum(m_ord, out=new_c_off_full[1:])
                new_h_off_full = np.empty(sorted_global_feeds.size + 1, dtype=np.int64)
                new_h_off_full[0] = 0
                np.cumsum(h_ord, out=new_h_off_full[1:])

                c_idx_local = (
                    np.repeat(c_local_starts - new_c_off_full[:-1], m_ord) + np.arange(total_c, dtype=np.int64)
                    if total_c > 0 else np.empty(0, dtype=np.int64)
                )
                h_idx_local = (
                    np.repeat(h_local_starts - new_h_off_full[:-1], h_ord) + np.arange(total_h, dtype=np.int64)
                    if total_h > 0 else np.empty(0, dtype=np.int64)
                )

                u_chunk = np.ascontiguousarray(user_emb_mm[sorted_global_feeds])
                fids_chunk = np.ascontiguousarray(feed_id_all[sorted_global_feeds])
                ts_chunk = np.ascontiguousarray(ts_all[sorted_global_feeds])
                uids_chunk = np.ascontiguousarray(uid_all[sorted_global_feeds])
                cand_gathered = {
                    col: np.ascontiguousarray(arr[c0:c1][c_idx_local]) if total_c > 0 else arr[:0]
                    for col, arr in cand_arrays.items()
                }
                hist_gathered = {
                    col: np.ascontiguousarray(arr[h0:h1][h_idx_local]) if total_h > 0 else arr[:0]
                    for col, arr in hist_arrays.items()
                }

                cuts = np.flatnonzero(sorted_sids[1:] != sorted_sids[:-1]) + 1
                bounds = np.r_[0, cuts, sorted_sids.size]
                for g_i in range(len(bounds) - 1):
                    lo, hi = int(bounds[g_i]), int(bounds[g_i + 1])
                    sid = int(sorted_sids[lo])
                    c_lo, c_hi = int(new_c_off_full[lo]), int(new_c_off_full[hi])
                    h_lo, h_hi = int(new_h_off_full[lo]), int(new_h_off_full[hi])
                    c_off_shard = pa.array(new_c_off_full[lo : hi + 1] - c_lo, type=pa.int32() if (c_hi - c_lo) < 2**31 else pa.int64())
                    h_off_shard = pa.array(new_h_off_full[lo : hi + 1] - h_lo, type=pa.int32() if (h_hi - h_lo) < 2**31 else pa.int64())
                    cols_pa: dict[str, pa.Array] = {
                        "feed_id": pa.array(fids_chunk[lo:hi]),
                        "timestamp": pa.array(ts_chunk[lo:hi]),
                        "user_id": pa.array(uids_chunk[lo:hi]),
                        "user_embedding": pa.FixedSizeListArray.from_arrays(
                            pa.array(u_chunk[lo:hi].reshape(-1), type=pa.int8()), 128
                        ),
                    }
                    for col, arr in cand_gathered.items():
                        cols_pa[col] = pa.ListArray.from_arrays(c_off_shard, pa.array(arr[c_lo:c_hi]))
                    for col, arr in hist_gathered.items():
                        cols_pa[col] = pa.ListArray.from_arrays(h_off_shard, pa.array(arr[h_lo:h_hi]))
                    writers[sid].write_table(pa.Table.from_pydict(cols_pa, schema=arrow_schema))

                del u_chunk, fids_chunk, ts_chunk, uids_chunk, cand_gathered, hist_gathered, c_idx_local, h_idx_local
                gc.collect()

    for tmp_p, dst_p in zip(tmp_paths, shard_paths, strict=True):
        os.replace(tmp_p, dst_p)

    return {
        "split": split,
        "feeds": int(n_feeds),
        "candidates": int(m_all.sum()),
        "history_events": int(h_all.sum()),
        "shards": int(eff_shards),
    }


def ensure_s26_compat_data(
    *,
    flat_dir: Path,
    competition_root: Path | None,
    compat_root: Path,
    n_train_shards: int = CANONICAL_TRAIN_SHARDS,
    n_val_shards: int = CANONICAL_VAL_SHARDS,
    n_test_shards: int = CANONICAL_TEST_SHARDS,
    chunk_feeds: int = 400_000,
    allow_missing_memmap: bool = False,
) -> tuple[Path, bool, dict[str, Any]]:
    """Return `(data_root, rebuilt_flag, meta)` ready for `train_gpu_handoff.py`."""
    if _has_existing_raw_impressions(competition_root, require_512_train=(n_train_shards == CANONICAL_TRAIN_SHARDS)):
        assert competition_root is not None
        return competition_root, False, {"source": "existing_competition_root", "root": str(competition_root)}

    marker = compat_root / "_REBUILD_COMPLETE.json"
    if marker.is_file():
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if (
                saved.get("n_train_shards") == int(n_train_shards)
                and _has_existing_raw_impressions(compat_root, require_512_train=(n_train_shards == CANONICAL_TRAIN_SHARDS))
            ):
                stamps_ok = all(
                    Path(entry["path"]).is_file()
                    and Path(entry["path"]).stat().st_size == entry["size"]
                    and Path(entry["path"]).stat().st_mtime_ns == entry["mtime_ns"]
                    for entry in saved.get("shard_stamps", [])
                )
                if stamps_ok:
                    _log(f"Reusing complete flat->parquet reconstruction at {compat_root}")
                    return compat_root, True, saved
        except Exception:
            pass

    t0 = time.perf_counter()
    _unlink_tree_safely(compat_root)
    compat_root.mkdir(parents=True, exist_ok=True)
    split_specs = (
        ("train", n_train_shards),
        ("val", n_val_shards),
        ("test", n_test_shards),
    )
    split_stats: dict[str, Any] = {}
    shard_stamps: list[dict[str, Any]] = []
    for split, n_sh in split_specs:
        flat_sp = flat_dir / split
        if not (flat_sp / "feeds.parquet").is_file():
            raise FileNotFoundError(f"Missing flat split directory/feeds.parquet: {flat_sp}")
        dst_sp = compat_root / split
        dst_sp.mkdir(parents=True, exist_ok=True)
        has_mm = False
        if competition_root is not None:
            has_mm = _link_or_copy_item_embeddings(competition_root / split, dst_sp)
        if not has_mm and not allow_missing_memmap:
            raise FileNotFoundError(
                f"Missing {split}/item_embeddings/{{data.memmap, data.meta}} under {competition_root}"
            )
        _log(f"Reconstructing {split} impressions/*.parquet from {flat_sp} ({n_sh} target shards)...")
        split_stats[split] = rebuild_s26_compat_split_from_flat(
            split, flat_sp, dst_sp, n_shards=n_sh, chunk_feeds=chunk_feeds
        )
        for p in sorted((dst_sp / "impressions").glob("*.parquet")):
            st = p.stat()
            shard_stamps.append({"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns})

    meta = {
        "source": "rebuilt_from_flat",
        "flat_dir": str(flat_dir),
        "competition_root": str(competition_root) if competition_root is not None else None,
        "n_train_shards": int(n_train_shards),
        "rebuild_sec": round(time.perf_counter() - t0, 2),
        "splits": split_stats,
        "shard_stamps": shard_stamps,
    }
    _write_json(marker, meta)
    _log(f"Rebuilt compat parquets in {meta['rebuild_sec']:.1f}s -> {compat_root}")
    return compat_root, True, meta


def audit_prediction_parquet(
    pq_path: Path,
    flat_split_dir: Path,
    *,
    allow_partial_export: bool = False,
) -> dict[str, Any]:
    """Strictly verify Int32/Int32/Float32 schema, 1:1 flat key order, 0 NaN/Inf/dups/const_feeds/ties."""
    import polars as pl

    df = pl.read_parquet(pq_path)
    expected_schema = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    if dict(df.schema) != expected_schema:
        raise ValueError(f"{pq_path}: unexpected schema {dict(df.schema)}, expected {expected_schema}")

    for col in ("feed_id", "item_id", "score"):
        if df[col].null_count() != 0:
            raise ValueError(f"{pq_path}: column {col} contains {df[col].null_count()} nulls")

    fids = df["feed_id"].to_numpy()
    iids = df["item_id"].to_numpy()
    scores = df["score"].to_numpy()
    n_rows = int(scores.size)
    if n_rows == 0 or not np.all(np.isfinite(scores)):
        raise ValueError(f"{pq_path}: empty or non-finite score array (n={n_rows})")

    if n_rows > 1:
        ascending = bool(
            np.all((fids[1:] > fids[:-1]) | ((fids[1:] == fids[:-1]) & (iids[1:] > iids[:-1])))
        )
        if not ascending:
            raise ValueError(f"{pq_path}: rows are not strictly ascending & unique by (feed_id, item_id)")

    # Cross-check exact 1:1 key order against flat split arrays.
    feeds_flat = pl.read_parquet(flat_split_dir / "feeds.parquet", columns=["feed_id", "M"])
    flat_fids_per_cand = np.repeat(feeds_flat["feed_id"].to_numpy(), feeds_flat["M"].to_numpy()).astype(np.int32)
    flat_iids = np.load(flat_split_dir / "cand_item_id.npy", mmap_mode="r").astype(np.int32)
    flat_ord = np.lexsort((flat_iids, flat_fids_per_cand))
    exp_fids = flat_fids_per_cand[flat_ord]
    exp_iids = flat_iids[flat_ord]
    if fids.shape != exp_fids.shape or not np.array_equal(fids, exp_fids) or not np.array_equal(iids, exp_iids):
        raise ValueError(f"{pq_path}: (feed_id, item_id) keys do not match canonical 1:1 flat order")

    boundaries = np.flatnonzero(fids[1:] != fids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, n_rows]
    n_feeds = int(starts.size)
    const_feeds = 0
    ties_feeds = 0
    for a, b in zip(starts.tolist(), ends.tolist()):
        if b - a <= 1:
            continue
        sub = scores[a:b]
        if float(sub.min()) == float(sub.max()):
            const_feeds += 1
        if np.unique(sub).size < (b - a):
            ties_feeds += 1
    if const_feeds != 0:
        raise ValueError(f"{pq_path}: found {const_feeds} constant multi-item feeds (must be 0)")
    if ties_feeds != 0:
        raise ValueError(f"{pq_path}: found {ties_feeds} feeds with within-feed Float32 ties")

    if not allow_partial_export:
        exp_map = {"val": (1_389_971, 14_423), "test": (2_904_806, 28_595)}
        sp_name = flat_split_dir.name
        if sp_name in exp_map and (n_rows, n_feeds) != exp_map[sp_name]:
            raise ValueError(f"{pq_path}: got ({n_rows}, {n_feeds}), expected {exp_map[sp_name]}")

    sc64 = scores.astype(np.float64)
    return {
        "rows": n_rows,
        "feeds": n_feeds,
        "schema": "Int32/Int32/Float32",
        "nulls": 0,
        "nan_inf": 0,
        "duplicate_keys": 0,
        "key_order_1_to_1_match": True,
        "const_feeds": const_feeds,
        "ties_feeds": ties_feeds,
        "score_mean": float(sc64.mean()),
        "score_std": float(sc64.std()),
        "score_min": float(sc64.min()),
        "score_q50": float(np.median(sc64)),
        "score_max": float(sc64.max()),
        "sha256": _sha256_file(pq_path),
        "bytes": int(pq_path.stat().st_size),
    }


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _write_sha256sums(out_dir: Path, files: list[Path]) -> Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    tmp = sums_path.with_name(f".SHA256SUMS.txt.tmp.{os.getpid()}")
    lines = [f"{_sha256_file(f)}  {f.name}\n" for f in sorted(files, key=lambda p: p.name)]
    tmp.write_text("".join(lines), encoding="utf-8", newline="\n")
    os.replace(tmp, sums_path)
    return sums_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    runs_env = os.environ.get("AVITO_RUNS")
    g153_out = str(Path(runs_env) / "tab_gen2_v4") if runs_env else None
    g153_work = os.environ.get("AVITO_WORK")
    default_work = Path(g153_work).resolve() / "tab_gen2_v4_work" if g153_work else Path("work") / "tab_gen2_v4_work"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handoff-dir", type=Path, default=None, help="Override the trainer directory (default: this folder)")
    ap.add_argument("--flat-dir", type=Path, default=None)
    ap.add_argument("--competition-root", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=default_work)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(g153_out).resolve() if g153_out else None)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--member", type=str, default=None)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--loss", choices=("ovn", "softclone_c93", "gated_softclone_c93"), default="softclone_c93")
    ap.add_argument("--batch-feeds", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--weight-decay", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--teacher-weight", type=float, default=0.0)
    ap.add_argument("--max-rss-gib", type=float, default=140.0)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--corpus-partitions", type=int, default=128)
    ap.add_argument("--max-ckpt-mb", type=float, default=450.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--shm-min-free-gib", type=float, default=MIN_SHM_FREE_GIB)
    ap.add_argument("--shm-root", type=Path, default=SHM_ROOT)
    ap.add_argument("--chunk-feeds", type=int, default=400_000)

    # Test / diagnostic flags forwarded cleanly.
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--train-shards", type=int, default=CANONICAL_TRAIN_SHARDS)
    ap.add_argument("--val-shards", type=int, default=CANONICAL_VAL_SHARDS)
    ap.add_argument("--test-shards", type=int, default=CANONICAL_TEST_SHARDS)
    ap.add_argument("--allow-partial-train", action="store_true")
    ap.add_argument("--allow-partial-export", action="store_true")
    ap.add_argument("--allow-synthetic-eval-mask", action="store_true")
    ap.add_argument("--allow-missing-memmap", action="store_true")
    ap.add_argument("--plr-fit-feeds", type=int, default=2048)
    ap.add_argument("--save-every-steps", type=int, default=500)
    ap.add_argument("--eval-exclude-feeds", type=Path, default=None)
    ap.add_argument("--skip-pip", action="store_true")
    ap.add_argument("--skip-handoff-sha-check", action="store_true")
    ap.add_argument("--keep-temp-caches", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    args = _parse_args(argv)
    if args.teacher_weight != 0.0:
        raise ValueError(f"This wrapper supports strictly NoKD training (--teacher-weight 0), got {args.teacher_weight}")

    torch_mod, _np, _pl, _pa = _ensure_deps(skip_pip=args.skip_pip)

    handoff_dir = (
        args.handoff_dir.resolve()
        if args.handoff_dir is not None
        else HERE.resolve()
    )
    handoff_script = handoff_dir / "train_gpu_handoff.py"
    if not handoff_script.is_file():
        raise FileNotFoundError(f"Missing handoff trainer: {handoff_script}")

    handoff_hashes: dict[str, str] = {}
    if not args.skip_handoff_sha_check:
        handoff_hashes = verify_handoff_package(handoff_dir)
        _log(f"Verified {len(handoff_hashes)} files in {handoff_dir / 'SHA256SUMS.txt'}")

    paths = resolve_data_paths(flat_dir=args.flat_dir, competition_root=args.competition_root)
    if "flat_dir" not in paths:
        raise FileNotFoundError("Could not resolve flat_dir (set --flat-dir, AVITO_PATHS, or AVITO_FEATS)")
    flat_dir = paths["flat_dir"]
    comp_root = paths.get("competition_root")

    local_work = Path(args.work_dir).resolve()
    local_work.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir.resolve() if args.ckpt_dir is not None else (local_work / "checkpoints")
    out_dir = args.out_dir.resolve() if args.out_dir is not None else (local_work / "out")
    out_dir.mkdir(parents=True, exist_ok=True)

    job_id = f"tab_gen2_v4_s{args.seed}"
    member = args.member or f"tab_gen2_v4_s{args.seed}"
    device = args.device if args.device != "auto" else ("cuda:0" if torch_mod.cuda.is_available() else "cpu")
    corpus_cache_dir, shm_info = select_corpus_cache_dir(
        local_work, job_id, shm_root=args.shm_root, min_free_gib=args.shm_min_free_gib
    )
    _log(f"Corpus cache dir ({'shm' if shm_info['used_shm'] else 'disk fallback'}): {corpus_cache_dir}")

    compat_root = local_work / "s26_compat"
    handoff_work = local_work / "handoff_work"
    handoff_work.mkdir(parents=True, exist_ok=True)

    eval_feeds = args.eval_exclude_feeds.resolve() if args.eval_exclude_feeds else (handoff_dir / "eval_feeds_10791.txt")
    max_chunk_min = 200.0

    child_proc: subprocess.Popen[str] | None = None
    sigterm_received = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        sigterm_received = True
        if child_proc is not None and child_proc.poll() is None:
            try:
                child_proc.terminate()
            except OSError:
                pass

    prev_sig = signal.signal(signal.SIGTERM, _on_sigterm)
    rebuilt_flag = False
    completed_cleanly = False
    data_root_used: Path | None = None
    try:
        data_root_used, rebuilt_flag, compat_meta = ensure_s26_compat_data(
            flat_dir=flat_dir,
            competition_root=comp_root,
            compat_root=compat_root,
            n_train_shards=args.train_shards,
            n_val_shards=args.val_shards,
            n_test_shards=args.test_shards,
            chunk_feeds=args.chunk_feeds,
            allow_missing_memmap=args.allow_missing_memmap,
        )

        # Explicitly pass `--model tab_v2 --preset v100_full --dtype bf16` (no `--dtype auto`!).
        cmd = [
            sys.executable, "-B", "-u", str(handoff_script),
            "--stage", "train",
            "--model", "tab_v2",
            "--preset", "v100_full",
            "--device", device,
            "--dtype", args.dtype,
            "--loss", args.loss,
            "--batch-feeds", str(args.batch_feeds),
            "--grad-accum", str(args.grad_accum),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay),
            "--warmup-steps", str(args.warmup_steps),
            "--ema-decay", str(args.ema_decay),
            "--seed", str(args.seed),
            "--member", member,
            "--teacher-weight", "0",
            "--data-root", str(data_root_used),
            "--work-dir", str(handoff_work),
            "--ckpt-dir", str(ckpt_dir),
            "--eval-exclude-feeds", str(eval_feeds),
            "--corpus-history-cache-dir", str(corpus_cache_dir),
            "--corpus-history-partitions", str(args.corpus_partitions),
            "--max-rss-gib", str(args.max_rss_gib),
            "--num-threads", str(args.num_threads),
            "--max-chunk-minutes", f"{max_chunk_min:.2f}",
            "--chunk-stop-exit-code", "76",
            "--max-ckpt-mb", str(args.max_ckpt_mb),
            "--plr-fit-feeds", str(args.plr_fit_feeds),
            "--save-every-steps", str(args.save_every_steps),
        ]
        if (ckpt_dir / "CURRENT").is_file() or (handoff_work / "prep_resume_marker.json").is_file():
            cmd.append("--resume")
        if args.max_steps is not None:
            cmd += ["--max-steps", str(args.max_steps)]
        if args.allow_partial_train:
            cmd.append("--allow-partial-train")
        if args.allow_partial_export:
            cmd.append("--allow-partial-export")
        if args.allow_synthetic_eval_mask:
            cmd.append("--allow-synthetic-eval-mask")
        if args.allow_missing_memmap:
            cmd.append("--allow-missing-memmap")

        child_env = dict(os.environ)
        # Isolate GPUHUB env vars so explicit --data-root / --work-dir / --ckpt-dir take strict effect.
        for k in (
            "GPUHUB_OUT", "GPUHUB_CKPT", "GPUHUB_IN", "GPUHUB_DATA_S26_FULL_TRAIN_20261115",
            "GPUHUB_DATA_S26_FULL_TRAIN_20261112", "GPUHUB_DATA_S26_FULL_VAL_20261112",
            "GPUHUB_DATA_S26_FULL_TEST_20261112", "GPUHUB_DEADLINE_MIN", "HUB_DEADLINE_MIN",
        ):
            child_env.pop(k, None)

        _log(f"Launching {handoff_script.name}: dtype={args.dtype}, batch_feeds={args.batch_feeds}, lr={args.lr}")
        t_train = time.perf_counter()
        child_proc = subprocess.Popen(cmd, cwd=str(handoff_dir), env=child_env, text=True)
        rc = child_proc.wait()
        train_sec = round(time.perf_counter() - t_train, 2)

        if rc == 76 or sigterm_received:
            _log(f"Handoff paused gracefully (rc={rc}, sigterm={sigterm_received}); exiting with pause code 3")
            return 3
        if rc != 0:
            raise RuntimeError(f"train_gpu_handoff.py exited with code {rc}")

        diag_root = handoff_work / "diagnostics" if (
            args.allow_partial_export or args.allow_partial_train
        ) else handoff_work
        export_base = diag_root / "predictions" if diag_root != handoff_work else handoff_work / "export"
        current_file = export_base / "CURRENT"
        if not current_file.is_file():
            raise FileNotFoundError(f"Missing export CURRENT pointer at {current_file}")
        gen_name = current_file.read_text(encoding="utf-8").strip()
        gen_dir = export_base / gen_name
        val_src = gen_dir / f"{member}__trainonly__val.parquet"
        test_src = gen_dir / f"{member}__trainonly__test.parquet"
        receipt_src = gen_dir / "train_cutoff_receipt.json"
        for required_f in (val_src, test_src, receipt_src):
            if not required_f.is_file():
                raise FileNotFoundError(f"Missing exported handoff file: {required_f}")

        val_dst = out_dir / val_src.name
        test_dst = out_dir / test_src.name
        receipt_dst = out_dir / "train_cutoff_receipt.json"
        _atomic_copy(val_src, val_dst)
        _atomic_copy(test_src, test_dst)
        _atomic_copy(receipt_src, receipt_dst)

        val_audit = audit_prediction_parquet(
            val_dst, flat_dir / "val", allow_partial_export=args.allow_partial_export
        )
        test_audit = audit_prediction_parquet(
            test_dst, flat_dir / "test", allow_partial_export=args.allow_partial_export
        )

        receipt_obj = json.loads(receipt_dst.read_text(encoding="utf-8"))
        summary_path = diag_root / "run_summary.json"
        summary_obj = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

        report = {
            "family": "tab_gen2_v4_v100",
            "member": member,
            "seed": int(args.seed),
            "model": "tab_v2",
            "preset": "v100_full",
            "dtype": args.dtype,
            "loss": args.loss,
            "batch_feeds": int(args.batch_feeds),
            "lr": float(args.lr),
            "max_rss_gib": float(args.max_rss_gib),
            "num_threads": int(args.num_threads),
            "teacher_weight": float(args.teacher_weight),
            "device": device,
            "corpus_cache": shm_info,
            "data_source": compat_meta,
            "handoff_sha256sums_count": len(handoff_hashes),
            "elapsed_sec": {
                "total": round(time.perf_counter() - t_start, 2),
                "train_and_export": train_sec,
            },
            "exports": {"val": val_audit, "test": test_audit},
            "receipt": receipt_obj,
            "run_summary": summary_obj,
        }
        report_path = out_dir / "report.json"
        _write_json(report_path, report)
        _write_sha256sums(out_dir, [val_dst, test_dst, receipt_dst, report_path])
        completed_cleanly = True
        _log(
            f"Completed cleanly in {report['elapsed_sec']['total']:.1f}s -> {out_dir} "
            f"(val={val_audit['rows']:,}, test={test_audit['rows']:,}, const_feeds=0)"
        )
        return 0
    finally:
        signal.signal(signal.SIGTERM, prev_sig)
        if not args.keep_temp_caches:
            if shm_info.get("used_shm") or completed_cleanly:
                _unlink_tree_safely(corpus_cache_dir)
            if completed_cleanly and rebuilt_flag:
                _unlink_tree_safely(compat_root)


if __name__ == "__main__":
    sys.exit(main())
