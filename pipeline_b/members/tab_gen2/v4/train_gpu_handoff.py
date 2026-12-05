"""Turnkey streaming GPU trainer & g148 exporter for `tesla-v100` (`aio1 GPU 3`, Volta `sm_70`)
and `rtx5060ti-matvey` (`sm_120` BF16).

Compatible with `Python 3.11.2` + `torch 2.5.1+cu124` (`0` `Muon`, `0` Triton/FlashAttn, `0` PyTorch 2.6+ APIs),
and safe to invoke BOTH as a standalone flat-directory script (`python train_gpu_handoff.py ...` from any CWD)
AND as a package module (`python -m gpu_handoff.train_gpu_handoff ...`).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace as dataclass_replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
import threading
import time

_MODULE_IMPORT_T0: float = time.monotonic()

from typing import Any

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from corpus_history_table import (
        CAUSAL_MODE, CORPUS_FEATURE_NAMES, CORPUS_TRANSFORM_VERSION, DEFAULT_SCALING_MODE,
        CorpusHistoryTable, _drop_file_cache,
    )
    from teacher_kd_loader import (
        TeacherKDLoader, combine_teacher_loss, directed_aux_kd_loss, standardize_teacher_logits,
    )
    from gated_softclone_loss import gated_per_pos_softclone_ovn_loss  # type: ignore[import-not-found]
    from safety_guards import (  # type: ignore[import-not-found]
        _sync_directory,
        _try_enable_local_arrow_overlay,
        apply_host_safety,
        assert_eval_firewall,
        atomic_export_generation,
        cuda_supports_native_bf16,
        export_g148_parquet,
        get_current_rss_bytes,
    )
    from tab_v2_matchblock import TABv2Config, TABv2Ranker  # type: ignore[import-not-found]
    from unified_hstu_tab import (  # type: ignore[import-not-found]
        ChunkedCheckpointManager,
        DenseOnlyEMA,
        PersistentInt8EmbeddingStore,
        ShardEmbeddingBank,
        UnifiedHSTUTabConfig,
        UnifiedHSTUTabRanker,
        collate_raw_avito_parquet_rows,
        per_pos_softclone_ovn_loss,
        restore_rng_states,
        snapshot_rng_states,
        validate_embedding_memmap,
    )
else:
    _THIS_DIR = Path(__file__).resolve().parent
    from .corpus_history_table import (
        CAUSAL_MODE, CORPUS_FEATURE_NAMES, CORPUS_TRANSFORM_VERSION, DEFAULT_SCALING_MODE,
        CorpusHistoryTable, _drop_file_cache,
    )
    from .teacher_kd_loader import (
        TeacherKDLoader, combine_teacher_loss, directed_aux_kd_loss, standardize_teacher_logits,
    )
    from .gated_softclone_loss import gated_per_pos_softclone_ovn_loss
    from .safety_guards import (
        _sync_directory,
        _try_enable_local_arrow_overlay,
        apply_host_safety,
        assert_eval_firewall,
        atomic_export_generation,
        cuda_supports_native_bf16,
        export_g148_parquet,
        get_current_rss_bytes,
    )
    from .tab_v2_matchblock import TABv2Config, TABv2Ranker
    from .unified_hstu_tab import (
        ChunkedCheckpointManager,
        DenseOnlyEMA,
        PersistentInt8EmbeddingStore,
        ShardEmbeddingBank,
        UnifiedHSTUTabConfig,
        UnifiedHSTUTabRanker,
        collate_raw_avito_parquet_rows,
        per_pos_softclone_ovn_loss,
        restore_rng_states,
        snapshot_rng_states,
        validate_embedding_memmap,
    )


class _PreparationInterruptedError(RuntimeError):
    """The host asked to stop before preparation completed."""


class _ExportInterruptedError(RuntimeError):
    """Raised internally when `SIGTERM`/`SIGINT` or hard chunk deadline interrupts val/test export."""

# Canonical g148 split row & feed counts (hvz_lib.py contract).
CANONICAL_G148_COUNTS: dict[str, tuple[int, int]] = {
    "val": (1_389_971, 14_423),
    "test": (2_904_806, 28_595),
}
CANONICAL_TRAIN_FEEDS: int = 3_151_208
CANONICAL_TRAIN_SHARDS: int = 512

# Pinned canonical EVAL exclusion mask (`eval_feeds_10791.txt`).
CANONICAL_EVAL_FEEDS_COUNT: int = 10_791
CANONICAL_EVAL_FEEDS_SHA256: str = "6a7f977be4ecc5072381802a2765cf2933081a6dcb2241b4262001748b672c9d"

# Support both `20261115` and legacy `20261112` Tesla cache env keys for train!
GPUHUB_SPLIT_ENV_CANDIDATES: dict[str, tuple[str, ...]] = {
    "train": ("GPUHUB_DATA_S26_FULL_TRAIN_20261115", "GPUHUB_DATA_S26_FULL_TRAIN_20261112"),
    "val": ("GPUHUB_DATA_S26_FULL_VAL_20261112",),
    "test": ("GPUHUB_DATA_S26_FULL_TEST_20261112",),
}

# Exact 305-position examination propensity curve from `fedos/packages/g139_histfix/pkg/debias_n128.py:29-61`.
PROPENSITY_MH_305: tuple[float, ...] = (
    1.000000, 0.824531, 0.655912, 0.581472, 0.515128, 0.471803, 0.446332, 0.427596, 0.405094, 0.394814,
    0.378542, 0.359887, 0.342997, 0.329414, 0.321285, 0.310249, 0.293484, 0.289965, 0.286488, 0.273021,
    0.269747, 0.266250, 0.255829, 0.252762, 0.245866, 0.242918, 0.240005, 0.237127, 0.234283, 0.231474,
    0.228698, 0.224978, 0.222280, 0.216521, 0.213925, 0.211360, 0.207032, 0.204549, 0.202096, 0.199673,
    0.196950, 0.192544, 0.191834, 0.191126, 0.190421, 0.189719, 0.189019, 0.188322, 0.187627, 0.186935,
    0.186245, 0.185558, 0.184873, 0.184191, 0.179669, 0.179006, 0.178345, 0.177688, 0.177032, 0.176379,
    0.171511, 0.170878, 0.170248, 0.166369, 0.165755, 0.165144, 0.164534, 0.162726, 0.162126, 0.161238,
    0.160644, 0.160051, 0.159460, 0.158872, 0.156950, 0.154917, 0.154346, 0.153776, 0.153209, 0.152644,
    0.152081, 0.151520, 0.150961, 0.147349, 0.146806, 0.146264, 0.145725, 0.145187, 0.144652, 0.143108,
    0.142580, 0.138283, 0.137773, 0.137265, 0.136758, 0.136254, 0.135751, 0.135250, 0.134751, 0.131803,
    0.131426, 0.131268, 0.131219, 0.131171, 0.131122, 0.131074, 0.131025, 0.130976, 0.130928, 0.130879,
    0.130831, 0.130782, 0.130733, 0.130685, 0.130637, 0.130588, 0.129673, 0.124612, 0.124566, 0.124520,
    0.124473, 0.124427, 0.124381, 0.124335, 0.124289, 0.124243, 0.124197, 0.124151, 0.124105, 0.124058,
    0.124012, 0.123186, 0.123140, 0.123094, 0.121841, 0.121795, 0.121750, 0.121705, 0.121660, 0.121615,
    0.121570, 0.121525, 0.121479, 0.121434, 0.121389, 0.121344, 0.121299, 0.121254, 0.121209, 0.121164,
    0.121119, 0.121074, 0.121030, 0.120985, 0.120940, 0.120895, 0.120850, 0.120805, 0.120377, 0.120332,
    0.120287, 0.120243, 0.116479, 0.116436, 0.116393, 0.116349, 0.116306, 0.116263, 0.116220, 0.115218,
    0.115176, 0.115133, 0.115090, 0.115048, 0.115005, 0.114962, 0.114920, 0.114877, 0.114834, 0.114792,
    0.113060, 0.113018, 0.112977, 0.112935, 0.112893, 0.112851, 0.112809, 0.112767, 0.112725, 0.112683,
    0.112642, 0.112600, 0.112558, 0.112516, 0.112475, 0.112433, 0.112391, 0.112349, 0.112308, 0.112266,
    0.112224, 0.112183, 0.112141, 0.112100, 0.112058, 0.112016, 0.111975, 0.111933, 0.111892, 0.111850,
    0.111809, 0.111767, 0.111726, 0.111684, 0.111643, 0.111602, 0.111560, 0.111519, 0.111477, 0.111436,
    0.111395, 0.111353, 0.111312, 0.111271, 0.111230, 0.111188, 0.111147, 0.111106, 0.111065, 0.111023,
    0.110982, 0.110941, 0.110900, 0.110859, 0.110818, 0.110776, 0.110735, 0.110694, 0.110653, 0.110612,
    0.110571, 0.110530, 0.110489, 0.110448, 0.110407, 0.110366, 0.110325, 0.110284, 0.110243, 0.110202,
    0.110162, 0.110121, 0.110080, 0.110039, 0.109998, 0.109957, 0.109917, 0.109876, 0.109835, 0.109794,
    0.109754, 0.109713, 0.109672, 0.109631, 0.109591, 0.109550, 0.109510, 0.109469, 0.109428, 0.109388,
    0.109347, 0.109307, 0.109266, 0.109225, 0.109185, 0.109144, 0.109104, 0.109063, 0.109023, 0.108983,
    0.108942, 0.108902, 0.108861, 0.108821, 0.108781, 0.108740, 0.108700, 0.102935, 0.102896, 0.102858,
    0.102820, 0.102782, 0.102744, 0.102706, 0.102667, 0.102629, 0.102591, 0.102553, 0.102515, 0.102477,
    0.102439, 0.102401, 0.102363, 0.102325, 0.102287,
)
if len(PROPENSITY_MH_305) != 305:
    raise AssertionError(f"Expected 305 entries in PROPENSITY_MH_305, got {len(PROPENSITY_MH_305)}")
_LOG_PROP_305 = np.log(np.asarray(PROPENSITY_MH_305, dtype=np.float32)).astype(np.float32)
_CORPUS_ITEM_COUNT_IDX = CORPUS_FEATURE_NAMES.index("ih_tr_n")

_PARQUET_FEED_COLS: tuple[str, ...] = (
    "feed_id",
    "timestamp",
    "user_id",
    "category_id",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "item_id__embedding_idx",
    "item_id",
    "user_embedding",
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
    "cand_causal_tab",
)


@dataclass
class ResolvedRuntimePaths:
    work_dir: Path
    ckpt_dir: Path
    export_dir: Path
    data_root: Path | None
    eval_exclude_feeds: Path | None
    eval_exclude_users: Path | None
    val_es_feeds: Path | None
    resume: bool
    max_chunk_minutes: float
    split_env_roots: dict[str, list[Path]]
    diagnostic: bool = False


def _sha256_file_fast(path: Path, check_stop: Callable[[], None] = lambda: None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            check_stop()
            h.update(buf)
        _drop_file_cache(fh)
    return h.hexdigest()


def resolve_gpuhub_runtime(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> ResolvedRuntimePaths:
    """Resolve CLI arguments with native `tesla_direct` / `GPUHUB_*` environment defaults."""
    ev = os.environ if env is None else env

    if args.work_dir is not None:
        work_dir = Path(args.work_dir)
    elif ev.get("GPUHUB_OUT"):
        work_dir = Path(ev["GPUHUB_OUT"])
    else:
        raise ValueError("--work-dir is required when GPUHUB_OUT is not set")

    if args.ckpt_dir is not None:
        ckpt_dir = Path(args.ckpt_dir)
    else:
        base_ckpt_dir = Path(ev["GPUHUB_CKPT"]) if ev.get("GPUHUB_CKPT") else (work_dir / "checkpoints")
        if getattr(args, "stage", "train") == "val_es_ft":
            ckpt_dir = base_ckpt_dir / "stage_val_es_ft"
        else:
            ckpt_dir = base_ckpt_dir

    export_dir = work_dir / "export"

    # EVAL mask auto-discovery order: `--eval-exclude-feeds` -> `$GPUHUB_IN/eval_feeds_10791.txt` -> bundled copy!
    eval_excl_feeds: Path | None = Path(args.eval_exclude_feeds) if args.eval_exclude_feeds is not None else None
    if eval_excl_feeds is None and ev.get("GPUHUB_IN"):
        cand_in = Path(ev["GPUHUB_IN"]) / "eval_feeds_10791.txt"
        if cand_in.is_file():
            eval_excl_feeds = cand_in
    if eval_excl_feeds is None:
        bundled = _THIS_DIR / "eval_feeds_10791.txt"
        if bundled.is_file():
            eval_excl_feeds = bundled

    eval_excl_users: Path | None = Path(args.eval_exclude_users) if args.eval_exclude_users is not None else None
    val_es_feeds: Path | None = Path(args.val_es_feeds) if getattr(args, "val_es_feeds", None) is not None else None

    env_resume_raw = (ev.get("GPUHUB_RESUME") or ev.get("HUB_RESUME") or "").strip().lower()
    resume = bool(args.resume) or (env_resume_raw in ("1", "true", "yes", "on"))

    chunk_min = float(args.max_chunk_minutes)
    deadline_raw = (ev.get("GPUHUB_DEADLINE_MIN") or ev.get("HUB_DEADLINE_MIN") or "").strip()
    grace_raw = (ev.get("GPUHUB_GRACE_MIN") or ev.get("HUB_GRACE_MIN") or "").strip()
    if deadline_raw:
        grace_min = float(grace_raw) if grace_raw else 20.0
        soft_budget = max(1.0, float(deadline_raw) - max(grace_min, 5.0))
        chunk_min = min(chunk_min, soft_budget, 195.0)
    elif any(k in ev for k in ("GPUHUB_JOB_ID", "GPUHUB_CKPT", "GPUHUB_OUT")):
        chunk_min = min(chunk_min, 195.0)

    split_env_roots: dict[str, list[Path]] = {}
    for sp, var_names in GPUHUB_SPLIT_ENV_CANDIDATES.items():
        roots_for_sp: list[Path] = []
        for var_name in var_names:
            val_str = (ev.get(var_name) or "").strip()
            if val_str:
                roots_for_sp.append(Path(val_str))
        if roots_for_sp:
            split_env_roots[sp] = roots_for_sp

    data_root = Path(args.data_root) if args.data_root is not None else None
    return ResolvedRuntimePaths(
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        export_dir=export_dir,
        data_root=data_root,
        eval_exclude_feeds=eval_excl_feeds,
        eval_exclude_users=eval_excl_users,
        val_es_feeds=val_es_feeds,
        resume=resume,
        max_chunk_minutes=chunk_min,
        split_env_roots=split_env_roots,
    )


def resolve_runtime_dtype(
    dtype_arg: str,
    device: torch.device,
    preset: str,
    *,
    cpu_bf16: bool = False,
    cuda_capability: tuple[int, int] | None = None,
    bf16_probe_fn: Any = None,
) -> tuple[str, bool, bool, torch.dtype]:
    """Resolve `(effective_dtype_name, amp_enabled, use_fp16_grad_scaler, amp_torch_dtype)`."""
    choice = dtype_arg.strip().lower()
    if choice not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unsupported --dtype {dtype_arg!r}")

    has_hw_bf16 = (
        cuda_supports_native_bf16(
            device if device.type == "cuda" else None,
            cuda_capability=cuda_capability,
            bf16_probe_fn=bf16_probe_fn,
        )
        if (device.type == "cuda" or cuda_capability is not None)
        else False
    )

    if choice == "auto":
        if device.type != "cuda" and cuda_capability is None:
            eff = "bf16" if (cpu_bf16 and preset == "5060ti_m1") else "fp32"
        elif not has_hw_bf16 or preset == "v100_full":
            eff = "fp32"
        else:
            eff = "bf16"
    else:
        if choice == "bf16" and (device.type == "cuda" or cuda_capability is not None) and not has_hw_bf16:
            raise ValueError(
                "Hardware BF16 is NOT supported on this GPU (`sm_70` software emulation is 2.3x slower than FP32); "
                "use `--dtype fp32` or `--dtype fp16`."
            )
        eff = choice

    if device.type != "cuda" and cuda_capability is None:
        if eff == "bf16" and (cpu_bf16 or choice == "bf16"):
            return ("bf16", True, False, torch.bfloat16)
        return ("fp32", False, False, torch.float32)

    if eff == "fp16":
        return ("fp16", True, True, torch.float16)
    if eff == "bf16":
        return ("bf16", True, False, torch.bfloat16)
    return ("fp32", False, False, torch.float32)


def build_model(
    model_name: str, preset: str, *, n_tabular_features: int = 49,
    kd_mode: str = "direct", dedup_topk: bool = True, use_no_match_sink: bool = True,
    use_within_cat_pctrank: bool = True, use_clone_cluster: bool = True, use_shortterm_richness: bool = True,
    zero_corpus_control: bool = False,
) -> tuple[nn.Module, str]:
    """Instantiate `UnifiedHSTUTabRanker` or `TABv2Ranker` with requested hardware preset."""
    if model_name == "unified_hstu_tab":
        cfg = (
            UnifiedHSTUTabConfig.preset_5060ti_m1()
            if preset == "5060ti_m1"
            else UnifiedHSTUTabConfig.preset_v100_full()
        )
        return UnifiedHSTUTabRanker(cfg), cfg.amp_dtype
    if model_name == "tab_v2":
        cfg_t = TABv2Config.preset_5060ti() if preset == "5060ti_m1" else TABv2Config.preset_v100()
        cfg_t = dataclass_replace(
            cfg_t, n_tabular_features=n_tabular_features, kd_mode=kd_mode,
            dedup_topk=dedup_topk, use_no_match_sink=use_no_match_sink,
            use_within_cat_pctrank=use_within_cat_pctrank,
            use_clone_cluster=use_clone_cluster, use_shortterm_richness=use_shortterm_richness,
            zero_corpus_control=zero_corpus_control,
        )
        return TABv2Ranker(cfg_t), cfg_t.amp_dtype
    raise ValueError(f"Unsupported --model {model_name!r}")


def _model_upgrade_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "kd_mode": args.kd_mode,
        "dedup_topk": args.dedup_topk,
        "use_no_match_sink": args.use_no_match_sink,
        "use_within_cat_pctrank": args.use_within_cat_pctrank,
        "use_clone_cluster": args.use_clone_cluster,
        "use_shortterm_richness": args.use_shortterm_richness,
        "zero_corpus_control": args.zero_corpus_control,
    }


def _upgrade_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "teacher_weight": float(args.teacher_weight),
        "cold_pos_weight": float(args.cold_pos_weight),
        "kd_temp": float(args.kd_temp),
        **_model_upgrade_settings(args),
    }


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup over `warmup_steps` followed by cosine decay down to `min_lr_ratio`."""
    w_steps = max(0, int(warmup_steps))
    t_steps = max(w_steps + 1, int(total_steps))
    min_ratio = float(np.clip(min_lr_ratio, 0.0, 1.0))

    def _lr_lambda(current_step: int) -> float:
        if w_steps > 0 and current_step < w_steps:
            return float(current_step + 1) / float(w_steps)
        if current_step >= t_steps:
            return min_ratio
        progress = float(current_step - w_steps) / float(max(1, t_steps - w_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _load_id_file(path: Path) -> np.ndarray:
    """Load feed_id or user_id list; hard-reject any target/label artifact and empty files."""
    low_name = path.name.lower()
    if "target" in low_name or "label" in low_name:
        raise ValueError(
            f"Leakage firewall: target/label file {path.name!r} is strictly forbidden in _load_id_file"
        )
    if not path.is_file():
        raise FileNotFoundError(f"ID list file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".txt", ".csv"):
        vals = [
            int(tok)
            for line in path.read_text(encoding="utf-8").splitlines()
            for tok in line.replace(",", " ").split()
            if tok and not line.lstrip().startswith("#")
        ]
        arr = np.asarray(vals, dtype=np.int64)
    elif suffix == ".bin":
        arr = np.frombuffer(path.read_bytes(), dtype="<i4").astype(np.int64)
    elif suffix == ".npy":
        arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.int64).ravel()
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            arr = np.asarray(obj, dtype=np.int64)
        else:
            arr = None  # type: ignore[assignment]
            for k in ("eval_feed_ids", "eval_user_ids", "feed_ids", "user_ids"):
                if k in obj:
                    arr = np.asarray(obj[k], dtype=np.int64)
                    break
            if arr is None:
                raise ValueError(f"Unrecognized JSON ID list schema in {path}")
    else:
        raise ValueError(f"Unsupported exclusion file format: {path}")

    if arr.size == 0:
        raise ValueError(f"ID list file {path} is empty (refusing empty exclusion/membership mask)")
    return arr


def _load_verified_eval_feeds(path: Path | None, *, allow_synthetic: bool = False) -> np.ndarray:
    """Load and pin-verify the canonical 10,791-feed EVAL exclusion mask (`Sol P0-4`)."""
    if path is None:
        raise ValueError("Missing EVAL exclusion mask (`--eval-exclude-feeds` or bundled `eval_feeds_10791.txt`)")
    raw_ids = _load_id_file(path)
    uniq_ids = np.unique(raw_ids)
    if uniq_ids.size == 0:
        raise ValueError(f"EVAL exclusion mask {path} contains 0 unique IDs")
    if not allow_synthetic:
        actual_sha = _sha256_file_fast(path)
        if uniq_ids.size != CANONICAL_EVAL_FEEDS_COUNT or actual_sha != CANONICAL_EVAL_FEEDS_SHA256:
            raise ValueError(
                f"EVAL mask verification failed for {path}: got {uniq_ids.size} unique IDs "
                f"(expected {CANONICAL_EVAL_FEEDS_COUNT}) and sha256={actual_sha} "
                f"(expected {CANONICAL_EVAL_FEEDS_SHA256}). Pass `--allow-synthetic-eval-mask` ONLY in unit tests."
            )
    return uniq_ids


def _read_parquet_rows(
    shard_path: Path,
    n_rows: int | None = None,
    *,
    include_target: bool = True,
) -> list[dict[str, Any]]:
    """Read feed dicts from one competition parquet shard (`target`-free when `include_target=False`)."""
    _try_enable_local_arrow_overlay()
    extra_cols: tuple[str, ...] = ("pos", "target") if include_target else ()
    try:
        import polars as pl  # type: ignore

        schema_cols = set(pl.read_parquet_schema(shard_path).keys())
        if include_target and "target" not in schema_cols:
            raise ValueError(f"Training shard {shard_path} requires a target column")
        want_cols = [c for c in (*_PARQUET_FEED_COLS, *extra_cols) if c in schema_cols]
        lf = pl.scan_parquet(shard_path).select(want_cols)
        if n_rows is not None:
            lf = lf.head(int(n_rows))
        df = lf.collect()
        rows = df.to_dicts()
        del df, lf
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(shard_path)
        schema_cols = set(pf.schema_arrow.names)
        if include_target and "target" not in schema_cols:
            raise ValueError(f"Training shard {shard_path} requires a target column")
        want_cols = [c for c in (*_PARQUET_FEED_COLS, *extra_cols) if c in schema_cols]
        batch_sz = min(max(1, int(n_rows)), 256) if n_rows is not None else 512
        rows: list[dict[str, Any]] = []
        for batch in pf.iter_batches(batch_size=batch_sz, columns=want_cols):
            rows.extend(batch.to_pylist())
            del batch
            if n_rows is not None and len(rows) >= n_rows:
                rows = rows[:n_rows]
                break
        del pf
    if include_target:
        for row in rows:
            target = row["target"]
            if not isinstance(target, list) or len(target) != len(row["item_id"]):
                raise ValueError(f"Training shard {shard_path}: target length must match item_id for feed_id={row['feed_id']}")
    gc.collect()
    return rows


def _read_parquet_id_pairs(shard_path: Path, *, max_rows: int | None = None) -> list[tuple[int, int]]:
    """Read ONLY `(feed_id, user_id)` metadata without touching `target` (`Sol P0-3`)."""
    _try_enable_local_arrow_overlay()
    try:
        import polars as pl  # type: ignore

        if "target" not in pl.read_parquet_schema(shard_path):
            raise ValueError(f"Training shard {shard_path} requires a target column")
        lf = pl.scan_parquet(shard_path).select(["feed_id", "user_id"])
        if max_rows is not None:
            lf = lf.head(int(max_rows))
        df = lf.collect()
        pairs = [
            (int(fid), int(uid) if uid is not None else 0)
            for fid, uid in zip(df["feed_id"].to_list(), df["user_id"].to_list())
        ]
        del df, lf
        return pairs
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        if "target" not in pq.read_schema(shard_path).names:
            raise ValueError(f"Training shard {shard_path} requires a target column")
        tbl = pq.read_table(shard_path, columns=["feed_id", "user_id"])
        if max_rows is not None:
            tbl = tbl.slice(0, int(max_rows))
        pairs = [
            (int(fid), int(uid) if uid is not None else 0)
            for fid, uid in zip(tbl["feed_id"].to_pylist(), tbl["user_id"].to_pylist())
        ]
        del tbl
        return pairs


def _read_filtered_val_es_rows(
    shard_path: Path,
    *,
    eval_fids: np.ndarray,
    eval_uids: np.ndarray,
    val_es_fids: np.ndarray | None = None,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Read filtered feed rows while strictly excluding sealed `eval_fids`/`eval_uids` BEFORE reading `target` (`Sol P0-3`)."""
    _try_enable_local_arrow_overlay()
    eval_fid_list = eval_fids.tolist()
    eval_uid_list = eval_uids[eval_uids > 0].tolist()
    es_fid_list = val_es_fids.tolist() if val_es_fids is not None else None

    try:
        import polars as pl  # type: ignore

        schema_cols = set(pl.read_parquet_schema(shard_path).keys())
        want_cols = [c for c in (*_PARQUET_FEED_COLS, "pos", "target") if c in schema_cols]
        lf = pl.scan_parquet(shard_path)
        cond = ~pl.col("feed_id").is_in(eval_fid_list)
        if eval_uid_list:
            cond = cond & ~pl.col("user_id").fill_null(0).is_in(eval_uid_list)
        if es_fid_list is not None:
            cond = cond & pl.col("feed_id").is_in(es_fid_list)
        lf = lf.filter(cond).select(want_cols)
        if max_rows is not None:
            lf = lf.head(int(max_rows))
        df = lf.collect()
        rows = df.to_dicts()
        del df, lf
        gc.collect()
        return rows
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        # Stage 1: Read ONLY `["feed_id", "user_id"]` (ZERO `target` access!) to identify surviving feeds per row group.
        fset = set(eval_fid_list)
        uset = set(eval_uid_list)
        esset = set(es_fid_list) if es_fid_list is not None else None

        pf = pq.ParquetFile(shard_path)
        schema_cols = set(pf.schema_arrow.names)
        want_cols = [c for c in (*_PARQUET_FEED_COLS, "pos", "target") if c in schema_cols]
        kept_fids_ordered: list[int] = []
        surviving_rgs: list[int] = []

        for rg_idx in range(pf.num_row_groups):
            rg_meta = pf.read_row_group(rg_idx, columns=["feed_id", "user_id"])
            rg_fids: list[int] = []
            for fid, uid in zip(rg_meta["feed_id"].to_pylist(), rg_meta["user_id"].to_pylist()):
                fid_i = int(fid)
                uid_i = int(uid) if uid is not None else 0
                if (
                    fid_i not in fset
                    and (uid_i <= 0 or uid_i not in uset)
                    and (esset is None or fid_i in esset)
                ):
                    rg_fids.append(fid_i)
                    kept_fids_ordered.append(fid_i)
                    if max_rows is not None and len(kept_fids_ordered) >= int(max_rows):
                        break
            del rg_meta
            if rg_fids:
                surviving_rgs.append(rg_idx)
            if max_rows is not None and len(kept_fids_ordered) >= int(max_rows):
                break

        del pf
        if not kept_fids_ordered or not surviving_rgs:
            return []

        # Stage 2: Push `("feed_id", "in", kept_fids_ordered)` filter directly into C++ Parquet reader so sealed
        # rows NEVER materialize in `pq.read_table(...)` (`Sol P0-3`)!
        kept_fid_set = set(kept_fids_ordered)
        filtered_tbl = pq.read_table(
            shard_path,
            columns=want_cols,
            filters=[("feed_id", "in", kept_fids_ordered)],
        )
        rows = [
            r
            for r in filtered_tbl.to_pylist()
            if int(r["feed_id"]) in kept_fid_set
            and (r.get("user_id") is None or int(r["user_id"]) <= 0 or int(r["user_id"]) not in uset)
        ]
        if max_rows is not None and len(rows) > int(max_rows):
            rows = rows[: int(max_rows)]
        del filtered_tbl
        gc.collect()
        return rows


def _parquet_row_count(shard_path: Path) -> int:
    _try_enable_local_arrow_overlay()
    try:
        import polars as pl  # type: ignore

        return int(pl.scan_parquet(shard_path).select(pl.len()).collect().item())
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        return int(pq.read_metadata(shard_path).num_rows)


def _resolve_sibling_memmap(shard_or_split_dir: Path) -> Path | None:
    """Locate `item_embeddings/data.memmap` next to an `impressions/` shard or split folder."""
    candidates = [
        shard_or_split_dir / "item_embeddings" / "data.memmap",
        shard_or_split_dir.parent / "item_embeddings" / "data.memmap",
        shard_or_split_dir.parent.parent / "item_embeddings" / "data.memmap",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def build_deterministic_shard_batches(
    rows: Sequence[dict[str, Any]],
    *,
    batch_feeds: int,
    seed: int,
    epoch: int,
    shard_idx: int,
    use_length_bucketing: bool = True,
    megabatch_feeds: int = 512,
    max_hist_len: int = 256,
    max_cand_len: int = 304,
    corpus_history: CorpusHistoryTable | None = None,
    corpus_split: str = "train",
) -> list[list[dict[str, Any]]]:
    """Deterministically permute & length-bucket shard feeds (`~2.5x` less padding waste, exact cursor resume)."""
    n = len(rows)
    bf = max(1, int(batch_feeds))
    if n == 0:
        return []

    if not use_length_bucketing:
        return [list(rows[st : st + bf]) for st in range(0, n, bf)]

    rng = np.random.default_rng(int(seed) * 1_000_003 + int(epoch) * 10_007 + int(shard_idx))
    perm = rng.permutation(n).tolist()
    mb_sz = max(bf, int(megabatch_feeds))
    batches: list[list[dict[str, Any]]] = []

    for mb_start in range(0, n, mb_sz):
        mb_indices = perm[mb_start : mb_start + mb_sz]
        mb_indices.sort(
            key=lambda idx: (
                min(len(rows[idx]["item_id"]), max_cand_len),
                min(len(rows[idx]["history__item_id"] or []), max_hist_len),
                idx,
            )
        )
        mb_batches = [[rows[i] for i in mb_indices[k : k + bf]] for k in range(0, len(mb_indices), bf)]
        if len(mb_batches) > 1:
            b_perm = rng.permutation(len(mb_batches)).tolist()
            mb_batches = [mb_batches[p] for p in b_perm]
        batches.extend(mb_batches)

    return batches


def _compute_batch_loss(
    loss_name: str,
    scores: torch.Tensor,
    collated: dict[str, torch.Tensor],
    cand_embs_unit: torch.Tensor,
    *,
    model: nn.Module | None = None,
    cold_pos_weight: float = 1.0,
) -> torch.Tensor:
    targets = collated["targets"]
    cand_mask = collated["cand_mask"].clone()
    cand_pos = collated["cand_pos"]

    # Exact `debias_n128.py:75-81` interior stop-collider check (`>= 2` interior slots)
    # + canonical 305-entry `log(PROPENSITY_MH_305)` + learnable train-only `pos_bias_delta`!
    pos_offset: torch.Tensor | None = None
    valid_pos = (cand_pos >= 0) & cand_mask
    if bool(valid_pos.any()):
        max_pos_b = cand_pos.masked_fill(~valid_pos, -1).amax(dim=1, keepdim=True)
        has_interior = (valid_pos & (cand_pos < max_pos_b)).sum(dim=1, keepdim=True) >= 2
        elig = torch.where(has_interior, valid_pos & (cand_pos < max_pos_b), valid_pos)
        cand_mask = torch.where(valid_pos, elig, cand_mask)

        prop_dev = torch.from_numpy(_LOG_PROP_305).to(device=scores.device)
        clamped_p = cand_pos.clamp(0, len(_LOG_PROP_305) - 1).long()
        base_prop = prop_dev[clamped_p]
        if model is not None and hasattr(model, "pos_bias_delta"):
            pos_delta = model.pos_bias_delta(clamped_p).squeeze(-1).float()  # type: ignore[operator]
            raw_off = base_prop + pos_delta
        else:
            raw_off = base_prop
        pos_offset = torch.where(valid_pos & cand_mask, raw_off, torch.zeros_like(scores, dtype=torch.float32))

    pos_weights: torch.Tensor | None = None
    if cold_pos_weight != 1.0:
        valid = collated["cand_mask"]
        causal_tab = collated.get("cand_causal_tab")
        causal_tab_present = collated.get("cand_causal_tab_present")
        causal_valid = torch.zeros_like(valid)
        is_cold = torch.zeros_like(valid)
        if causal_tab is not None:
            if causal_tab.shape != (*valid.shape, 3):
                raise ValueError("cand_causal_tab must have one 3-channel row per candidate")
            causal_valid = valid
            if causal_tab_present is not None:
                if causal_tab_present.shape != valid.shape[:1] or causal_tab_present.dtype != torch.bool:
                    raise ValueError("cand_causal_tab_present must be boolean with one entry per feed")
                causal_valid = valid & causal_tab_present.unsqueeze(-1)
            if bool((~torch.isfinite(causal_tab) & causal_valid.unsqueeze(-1)).any()):
                raise ValueError("cand_causal_tab must be finite for every valid candidate")
            is_cold = (causal_tab[..., 0] <= 0.0) & causal_valid

        corpus_valid = valid & ~causal_valid
        if bool(corpus_valid.any()):
            corpus = collated.get("cand_corpus_history")
            if corpus is None:
                corpus = collated.get("corpus_features")
            if corpus is None:
                raise ValueError("--cold-pos-weight != 1 requires cand_causal_tab or corpus features with ih_tr_n")
            if corpus.ndim != 3 or corpus.shape[:2] != valid.shape or corpus.shape[2] <= _CORPUS_ITEM_COUNT_IDX:
                raise ValueError("Corpus ih_tr_n must have one entry per candidate")
            item_count = corpus[..., _CORPUS_ITEM_COUNT_IDX]
            if bool((~torch.isfinite(item_count) & corpus_valid).any()):
                raise ValueError("Corpus ih_tr_n must be finite for every valid candidate")
            is_cold = is_cold | ((item_count == 0.0) & corpus_valid)
        pos_weights = torch.where(is_cold, float(cold_pos_weight), 1.0)

    if loss_name == "ovn":
        return per_pos_softclone_ovn_loss(
            scores=scores,
            targets=targets,
            cand_mask=cand_mask,
            cand_cats=collated["cand_cat"],
            cand_embs_unit=cand_embs_unit,
            alpha=1.0,
            cos_thresh=0.93,
            pos_offset=pos_offset,
            pos_weights=pos_weights,
        )
    if loss_name == "softclone_c93":
        return per_pos_softclone_ovn_loss(
            scores=scores,
            targets=targets,
            cand_mask=cand_mask,
            cand_cats=collated["cand_cat"],
            cand_embs_unit=cand_embs_unit,
            alpha=0.25,
            cos_thresh=0.93,
            pos_offset=pos_offset,
            pos_weights=pos_weights,
        )
    if loss_name == "gated_softclone_c93":
        return gated_per_pos_softclone_ovn_loss(
            scores=scores,
            targets=targets,
            cand_mask=cand_mask,
            cand_cats=collated["cand_cat"],
            cand_embs_unit=cand_embs_unit,
            alpha=0.25,
            cos_thresh=0.93,
            min_dup_deg=2.0,
            pos_offset=pos_offset,
            pos_weights=pos_weights,
        )
    raise ValueError(f"Unknown --loss {loss_name!r}")


def _forward_model(
    model: nn.Module,
    collated: dict[str, torch.Tensor],
    *,
    return_states: bool = False,
) -> Any:
    extra_kw: dict[str, Any] = {}
    if isinstance(model, TABv2Ranker):
        extra_kw["cand_item_id"] = collated.get("cand_item_id")
        extra_kw["hist_item_id"] = collated.get("hist_item_id")
        extra_kw["cand_corpus_history"] = collated.get("cand_corpus_history")
    return model(
        cand_f=collated["cand_f"],
        cand_emb=collated["cand_emb"],
        cand_cat=collated["cand_cat"],
        cand_mask=collated["cand_mask"],
        user_emb=collated["user_emb"],
        hist_emb=collated["hist_emb"],
        hist_cat=collated["hist_cat"],
        hist_event_type=collated["hist_event_type"],
        hist_event_source=collated["hist_event_source"],
        hist_mask=collated["hist_mask"],
        cand_causal_tab=collated.get("cand_causal_tab"),
        cand_sid_id=collated.get("cand_sid_id"),
        hist_sid_id=collated.get("hist_sid_id"),
        return_states=return_states,
        **extra_kw,
    )


def _compute_training_loss(
    args: argparse.Namespace,
    scores: torch.Tensor,
    collated: dict[str, torch.Tensor],
    cand_embs_unit: torch.Tensor,
    model: nn.Module,
    rows: Sequence[dict[str, Any]],
    teacher: TeacherKDLoader | None,
    *,
    candidate_states: torch.Tensor | None = None,
) -> torch.Tensor:
    hard = _compute_batch_loss(
        args.loss, scores, collated, cand_embs_unit, model=model, cold_pos_weight=float(args.cold_pos_weight),
    )
    if teacher is None or args.teacher_weight == 0.0:
        return hard
    width = scores.shape[1]
    aligned = teacher.align_feeds([r["feed_id"] for r in rows], [r["item_id"] for r in rows])
    if all(row is None or not len(row) for row in aligned):
        return hard
    target = np.zeros(tuple(scores.shape), dtype=np.float32)
    valid = np.zeros(tuple(scores.shape), dtype=bool)
    for b, row in enumerate(aligned):
        if row is not None:
            row = row[:width]
            target[b, :len(row)] = row
            valid[b, :len(row)] = True
    target_scores = torch.from_numpy(target).to(scores.device)
    valid_mask = torch.from_numpy(valid).to(scores.device) & collated["cand_mask"].bool()
    # Position corrections are exclusive to the hard loss.
    if args.kd_mode == "directed-aux":
        if not isinstance(model, TABv2Ranker) or model.aux_kd_head is None or candidate_states is None:
            raise ValueError("Directed auxiliary KD requires the TABv2 auxiliary head and candidate states")
        with torch.amp.autocast(scores.device.type, enabled=False):
            clean = candidate_states.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
            aux_logits = model.aux_kd_head(clean.to(model.aux_kd_head.weight.dtype)).squeeze(-1)
            teacher_support = valid_mask & ~target_scores.isneginf()
            z_teacher = standardize_teacher_logits(target_scores, teacher_support)
            z_teacher = z_teacher.masked_fill(valid_mask & ~teacher_support, -math.inf)
        return hard + args.teacher_weight * directed_aux_kd_loss(
            aux_logits, z_teacher, scores.detach(), valid_mask, temperature=args.kd_temp, kappa=2.0,
        )
    return combine_teacher_loss(hard, scores, target_scores, valid_mask, args.teacher_weight, args.kd_temp)


@torch.no_grad()
def _maybe_fit_plr_quantiles_from_rows(
    model: nn.Module,
    rows: Sequence[dict[str, Any]],
    *,
    emb_src: Path | np.ndarray | PersistentInt8EmbeddingStore | ShardEmbeddingBank | None,
    device: torch.device,
    min_feeds: int = 2048,
    chunk_feeds: int = 64,
    max_hist_len: int = 256,
    max_cand_len: int = 304,
    corpus_history: CorpusHistoryTable | None = None,
    corpus_split: str = "train",
) -> int:
    """Fit `PeriodicPLREncoder` quantile edges on `>= 2,048` shard-0 feeds (in bounded `no_grad` chunks)."""
    if not isinstance(model, TABv2Ranker) or bool(model.plr_encoder.quantiles_fitted.item()):
        return 0
    take_n = min(len(rows), max(1, int(min_feeds)))
    if take_n == 0:
        return 0

    valid_chunks: list[torch.Tensor] = []
    step_sz = max(1, int(chunk_feeds))
    for st in range(0, take_n, step_sz):
        sub_rows = list(rows[st : st + step_sz])
        collated = collate_raw_avito_parquet_rows(
            sub_rows,
            emb_memmap=emb_src,
            max_hist_len=max_hist_len,
            max_cand_len=max_cand_len,
            device=device,
            corpus_history=corpus_history,
            corpus_split=corpus_split,
        )
        cont, _, _, _ = model.build_continuous_features(
            cand_f=collated["cand_f"],
            cand_emb=collated["cand_emb"],
            user_emb=collated["user_emb"],
            cand_mask=collated["cand_mask"],
            cand_causal_tab=collated.get("cand_causal_tab"),
            cand_corpus_history=collated.get("cand_corpus_history"),
            cand_cat=collated.get("cand_cat"),
            cand_item_id=collated.get("cand_item_id"),
            hist_emb=collated.get("hist_emb"),
            hist_cat=collated.get("hist_cat"),
            hist_event_type=collated.get("hist_event_type"),
            hist_item_id=collated.get("hist_item_id"),
            hist_mask=collated.get("hist_mask"),
        )
        valid_chunks.append(cont[collated["cand_mask"].bool()].detach().cpu())
        del collated, cont

    if valid_chunks:
        all_valid = torch.cat(valid_chunks, dim=0)
        model.plr_encoder.fit_quantiles(all_valid.to(device))
        n_cand_fitted = int(all_valid.shape[0])
        del all_valid, valid_chunks
        return n_cand_fitted
    return 0


def _optimizer_step_with_scaler(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    ema: DenseOnlyEMA,
    use_fp16_cuda: bool,
    micro_in_accum: int,
    target_accum: int,
) -> bool:
    """Unscale, rescale partial epoch-tail accum if needed, clip, step, and guard EMA/scheduler on overflow."""
    rescale = float(target_accum) / float(max(1, micro_in_accum)) if micro_in_accum != target_accum else 1.0
    if use_fp16_cuda:
        scaler.unscale_(optimizer)
        if rescale != 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(rescale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        step_skipped = float(scaler.get_scale()) < old_scale
    else:
        if rescale != 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(rescale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step_skipped = False

    optimizer.zero_grad(set_to_none=True)
    if not step_skipped:
        ema.update(model)
        if scheduler is not None:
            scheduler.step()
    return not step_skipped


@torch.no_grad()
def _score_rows_flat(
    model: nn.Module,
    rows: Sequence[dict[str, Any]],
    *,
    emb_src: Path | np.ndarray | PersistentInt8EmbeddingStore | ShardEmbeddingBank | None,
    batch_feeds: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_hist_len: int = 256,
    max_cand_len: int = 304,
    should_stop_fn: Callable[[], bool] | None = None,
    corpus_history: CorpusHistoryTable | None = None,
    corpus_split: str = "val",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score inference feed rows (`target`-free & `pos`-free) and flatten valid `(feed_id, item_id, score)`."""
    model.eval()
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"
    fids_parts: list[np.ndarray] = []
    iids_parts: list[np.ndarray] = []
    scores_parts: list[np.ndarray] = []

    for st in range(0, len(rows), max(1, batch_feeds)):
        if should_stop_fn is not None and should_stop_fn():
            raise _ExportInterruptedError("Stop signal or chunk deadline reached during inference batch scoring")
        chunk = list(rows[st : st + max(1, batch_feeds)])
        collated = collate_raw_avito_parquet_rows(
            chunk,
            emb_memmap=emb_src,
            max_hist_len=max_hist_len,
            max_cand_len=max_cand_len,
            device=device,
            corpus_history=corpus_history,
            corpus_split=corpus_split,
        )
        with torch.amp.autocast(autocast_dev, dtype=amp_dtype, enabled=amp_enabled):
            scores = _forward_model(model, collated, return_states=False)

        mask_np = collated["cand_mask"].cpu().numpy()
        fid_np = collated["feed_id"].cpu().numpy()[:, None]
        iid_np = collated["cand_item_id"].cpu().numpy()
        sc_np = scores.float().cpu().numpy()

        fid_exp = np.broadcast_to(fid_np, mask_np.shape)[mask_np]
        iid_flat = iid_np[mask_np]
        sc_flat = sc_np[mask_np].astype(np.float32)

        fids_parts.append(fid_exp)
        iids_parts.append(iid_flat)
        scores_parts.append(sc_flat)

    if not fids_parts:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
        )
    return (
        np.concatenate(fids_parts, axis=0),
        np.concatenate(iids_parts, axis=0),
        np.concatenate(scores_parts, axis=0),
    )


def _read_ft_split_metadata(shard: Path) -> list[dict[str, Any]]:
    _try_enable_local_arrow_overlay()
    columns = ["feed_id", "user_id"]
    try:
        import polars as pl  # type: ignore
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        if "timestamp" in pq.read_schema(shard).names:
            columns.append("timestamp")
        return pq.read_table(shard, columns=columns).to_pylist()
    if "timestamp" in pl.read_parquet_schema(shard):
        columns.append("timestamp")
    return pl.read_parquet(shard, columns=columns).to_dicts()


def _audit_ft_split(
    shards: Sequence[Path], eval_fids: np.ndarray, val_es_fids: np.ndarray | None,
    extra_eval_uids: np.ndarray, *, strict: bool, check_stop: Callable[[], None],
    max_train_timestamp: int = 0, chrono_holdout_min_timestamp: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Audit the eligible FT train feeds and sealed EVAL holdout before loading labels."""
    eval_set = set(eval_fids.tolist())
    es_set = set(val_es_fids.tolist()) if val_es_fids is not None else None
    eval_uids = {uid for uid in extra_eval_uids.tolist() if uid > 0}
    holdout_ids: set[int] = set()
    train_rows, holdout_rows = [], []
    for shard in shards:
        check_stop()
        for row in _read_ft_split_metadata(shard):
            fid = int(row["feed_id"])
            if fid in eval_set:
                holdout_rows.append(row)
                holdout_ids.add(fid)
                uid = int(row["user_id"] or 0)
                if uid > 0:
                    eval_uids.add(uid)
            elif es_set is None or fid in es_set:
                train_rows.append(row)

    def bounds(rows: Sequence[dict[str, Any]]) -> dict[str, int | None]:
        dates = [int(ts) for row in rows if type(ts := row.get("timestamp")) is int]
        return {
            "feeds": len(rows),
            "missing_timestamps": len(rows) - len(dates),
            "min_timestamp": min(dates, default=None),
            "max_timestamp": max(dates, default=None),
        }

    eligible = [row for row in train_rows if int(row["user_id"] or 0) not in eval_uids]
    eligible_bounds = bounds(eligible)
    sealed_bounds = bounds(holdout_rows)
    selected_ids = None
    if max_train_timestamp > 0:
        if len({int(row["feed_id"]) for row in train_rows}) != len(train_rows):
            raise ValueError("Duplicate ES feed IDs prevent applying --ft-max-train-timestamp")
        eligible = [row for row in eligible
                    if type(row.get("timestamp")) is int and row["timestamp"] < max_train_timestamp]
        selected_ids = np.asarray(sorted(int(row["feed_id"]) for row in eligible), dtype=np.int64)
    if chrono_holdout_min_timestamp > 0:
        holdout_rows = [row for row in holdout_rows if type(row.get("timestamp")) is int
                        and row["timestamp"] >= chrono_holdout_min_timestamp]
    train = bounds(eligible) if max_train_timestamp > 0 else eligible_bounds
    holdout = bounds(holdout_rows) if chrono_holdout_min_timestamp > 0 else sealed_bounds
    train_max = train["max_timestamp"]
    holdout_min = holdout["min_timestamp"]
    missing_holdout = len(eval_set - holdout_ids)
    verified = (
        missing_holdout == 0 and eligible_bounds["missing_timestamps"] == sealed_bounds["missing_timestamps"] == 0
        and train_max is not None and holdout_min is not None and train_max < holdout_min
    )
    audit = {"strict": strict, "verified": verified, "missing_holdout_feeds": missing_holdout,
             "train": train, "holdout": holdout}
    if max_train_timestamp > 0 or chrono_holdout_min_timestamp > 0:
        audit.update(max_train_timestamp=max_train_timestamp,
                     chrono_holdout_min_timestamp=chrono_holdout_min_timestamp,
                     eligible_train=eligible_bounds, sealed_eval=sealed_bounds)
    print(json.dumps({"ft_chrono_split": audit}), file=sys.stderr, flush=True)
    if strict and not verified:
        raise ValueError("--ft-strict-chrono-split requires nonempty sets, complete timestamps and "
                         "max(FT train) < min(EVAL holdout)")
    return np.asarray(sorted(eval_uids), dtype=np.int64), selected_ids, audit


def _iter_split_shards(rt: ResolvedRuntimePaths, split: str) -> list[Path]:
    """Locate `impressions/*.parquet` safely without cross-split `--data-root` hijacking (`Sol P0-5`)."""
    search_roots: list[Path] = []
    if rt.data_root is not None:
        search_roots.extend(
            [
                rt.data_root / "competition" / split / "impressions",
                rt.data_root / split / "impressions",
            ]
        )
        # ONLY allow bare `data_root / "impressions"` if `data_root` explicitly names this split!
        if rt.data_root.name.lower() == split.lower():
            search_roots.append(rt.data_root / "impressions")

    for env_root in rt.split_env_roots.get(split, []):
        search_roots.extend(
            [
                env_root / split / "impressions",
                env_root / "competition" / split / "impressions",
                env_root / "impressions",
            ]
        )

    for cand in search_roots:
        if cand.is_dir():
            shards = sorted(cand.glob("*.parquet"))
            if shards:
                return shards
    raise FileNotFoundError(
        f"Could not find {split}/impressions/*.parquet via --data-root={rt.data_root} "
        f"or {GPUHUB_SPLIT_ENV_CANDIDATES.get(split)}"
    )


def _require_train_shard(shard: Path, rt: ResolvedRuntimePaths, *, discovered: bool = False) -> None:
    resolved = shard.resolve()
    for path in (shard, resolved):
        if any(part.lower() in ("val", "test") or part.lower().startswith(("s26_full_val_", "s26_full_test_"))
               for part in path.parts):
            raise ValueError(f"--stage train requires a train shard; found val/test path {shard}")
    split = resolved.parent.parent.name.lower() if resolved.parent.name.lower() == "impressions" else ""
    if discovered or split == "train" or split.startswith("s26_full_train_"):
        return
    try:
        if resolved in {path.resolve() for path in _iter_split_shards(rt, "train")}:
            return
    except FileNotFoundError:
        pass
    raise ValueError(f"--stage train requires a recognized train shard: {shard}")


def _check_trainonly_lineage(extra: dict[str, Any], *, diagnostic: bool = False) -> None:
    parent = extra.get("init_from")
    if (extra.get("stage") != "train" or extra.get("training_lineage") != "trainonly"
            or extra.get("diagnostic") is not diagnostic
            or (parent is not None and (not isinstance(parent, dict)
                                         or parent.get("source_lineage") != "trainonly"
                                         or parent.get("source_diagnostic") is True
                                         or not parent.get("source_sha256")))):
        raise ValueError("Train-only lineage required: expected stage=train and verified trainonly provenance")


def _validate_init_lineage(args: argparse.Namespace, extra: dict[str, Any]) -> None:
    if not isinstance(extra, dict):
        raise ValueError("--init-from requires valid checkpoint lineage metadata")
    if args.stage == "train":
        _check_trainonly_lineage(extra)
        return
    stage = extra.get("stage")
    lineage = extra.get("training_lineage")
    parent = extra.get("init_from")
    from_ft = isinstance(parent, dict) and parent.get("source_lineage") == "val_es_ft"
    if stage == "val_es_ft" or lineage == "val_es_ft" or from_ft:
        if not args.allow_ft_parent:
            raise ValueError("val_es_ft requires a Stage-1 parent. Use --allow-ft-parent to load an FT parent.")
    elif stage != "train" or lineage not in (None, "trainonly"):
        raise ValueError("val_es_ft requires verified Stage-1 parent metadata with stage=train")


def _warm_start(
    args: argparse.Namespace, ckpt_mgr: ChunkedCheckpointManager, model: nn.Module, ema: DenseOnlyEMA,
) -> dict[str, Any]:
    refit_quantiles = False

    def validate_extra(extra: dict[str, Any]) -> None:
        nonlocal refit_quantiles
        _validate_init_lineage(args, extra)
        if not isinstance(model, TABv2Ranker) or model.plr_encoder.num_features != 65:
            return
        expected = {"corpus_transform_version": CORPUS_TRANSFORM_VERSION, "scaling_mode": DEFAULT_SCALING_MODE}
        resume_inputs = extra.get("resume_inputs")
        records = (extra, resume_inputs) if isinstance(resume_inputs, dict) else (extra,)
        provenances = [record["feature_provenance"] for record in records if "feature_provenance" in record]
        provenances.extend(record for record in records if expected.keys() & record.keys())
        malformed_resume_inputs = resume_inputs is not None and not isinstance(resume_inputs, dict)
        mismatch = malformed_resume_inputs or not provenances or any(
            not isinstance(provenance, dict) or any(provenance.get(key) != value for key, value in expected.items())
            for provenance in provenances
        )
        if mismatch and not args.allow_corpus_transform_mismatch:
            raise ValueError(f"--init-from corpus transform mismatch: expected {expected} in parent provenance. "
                             "Use --allow-corpus-transform-mismatch to refit PLR quantiles.")
        refit_quantiles = (mismatch or model.cfg.zero_corpus_control
                           or any(isinstance(p, dict) and p.get("zero_corpus_control") is True for p in provenances))

    metadata = ckpt_mgr.load_weights_only(
        args.init_from, model=model, ema=ema, validate_extra=validate_extra,
        raw_live=args.init_from_raw_live, require_nokd_parent=args.require_nokd_parent,
    )
    if refit_quantiles:
        model.plr_encoder.quantiles_fitted.fill_(False)
        metadata["plr_quantiles_reset"] = True
    if args.require_nokd_parent:
        print(json.dumps({"init_from": metadata}), file=sys.stderr, flush=True)
    return metadata


def _quantiles_fitted(model: nn.Module) -> bool:
    return isinstance(model, TABv2Ranker) and bool(model.plr_encoder.quantiles_fitted.item())


def _strip_labels_for_inference(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k not in ("target", "pos")} for r in rows]


def _corpus_enabled(args: argparse.Namespace, rt: ResolvedRuntimePaths) -> bool:
    use_corpus = args.model == "tab_v2" and not (args.disable_corpus_history or args.bench_fp32_vs_fp16)
    if use_corpus:
        checkpoint = ChunkedCheckpointManager.current_path(rt.ckpt_dir) if rt.resume else args.init_from
        if checkpoint is not None:
            if checkpoint.is_dir():
                checkpoint = ChunkedCheckpointManager.current_path(checkpoint)
            payload, _ = ChunkedCheckpointManager.read_verified_checkpoint(
                checkpoint, require_nokd_parent=args.require_nokd_parent,
            )
            if not rt.resume:
                _validate_init_lineage(args, payload.get("extra", {}))
            state = payload.get("model_state_dict", payload)
            width = state["plr_encoder.bin_edges"].shape[0]
            if width not in (49, 65):
                raise ValueError(f"Unsupported checkpoint PLR width {width} in {checkpoint}")
            use_corpus = width == 65
    if args.require_corpus_cache_hit and not use_corpus:
        raise ValueError("--require-corpus-cache-hit requires a corpus-enabled (65-input) model, got use_corpus=False")
    return use_corpus


def _open_teacher(
    args: argparse.Namespace, rt: ResolvedRuntimePaths, resources: ExitStack, check_stop: Callable[[], None],
) -> TeacherKDLoader | None:
    if args.teacher_flat is not None or args.teacher_parquet_dir is not None:
        _try_enable_local_arrow_overlay()
    if args.teacher_flat is not None:
        return TeacherKDLoader.from_flat(
            args.teacher_flat, args.teacher_feeds, args.teacher_items,
            manifest_path=args.teacher_manifest, allow_unverified=args.allow_unverified_teacher,
            allow_missing=args.allow_missing_teacher_feeds, check_stop=check_stop, snapshot_dir=rt.work_dir,
        )
    if args.teacher_parquet_dir is not None:
        backing = resources.enter_context(TemporaryFile(dir=rt.work_dir))
        return TeacherKDLoader.from_parquet_dir(
            args.teacher_parquet_dir, backing,
            allow_missing=args.allow_missing_teacher_feeds, check_stop=check_stop,
        )
    return None


def _preflight_train_sources(
    train_shards: Sequence[Path], eval_fids: np.ndarray, teacher: TeacherKDLoader | None,
    check_stop: Callable[[], None], *, canonical: bool = False,
) -> None:
    """Check every raw train feed and query all required teacher keys before training."""
    all_fids = []
    for shard in train_shards:
        check_stop()
        if teacher is None:
            keys = _read_parquet_id_pairs(shard)
            feed_ids = [fid for fid, _ in keys]
            user_ids = [uid for _, uid in keys]
        else:
            import polars as pl
            if "target" not in pl.read_parquet_schema(shard):
                raise ValueError(f"Training shard {shard} requires a target column")
            keys = pl.read_parquet(shard, columns=["feed_id", "user_id", "item_id"])
            feed_ids = keys["feed_id"].to_numpy()
            user_ids = keys["user_id"].fill_null(0).to_numpy()
        assert_eval_firewall(
            train_feed_ids=feed_ids, train_user_ids=user_ids, eval_feed_ids=eval_fids,
            eval_user_ids=np.empty(0, dtype=np.int64),
        )
        if canonical:
            all_fids.append(np.asarray(feed_ids, dtype=np.int64))
        if teacher is not None:
            teacher.align_feeds(feed_ids, keys["item_id"].to_list(), user_ids=keys["user_id"].to_numpy())
    if canonical and np.unique(np.concatenate(all_fids)).size != CANONICAL_TRAIN_FEEDS:
        raise ValueError("Canonical train shards must cover 3,151,208 distinct feed IDs")


def _check_canonical_train_coverage(shards: Sequence[Path], feed_count: int) -> None:
    shard_numbers = [re.fullmatch(r"part-([0-9]+)(?:[._-].*)?\.parquet", shard.name) for shard in shards]
    numbers = {int(match[1]) for match in shard_numbers if match is not None}
    if (len(shards) != CANONICAL_TRAIN_SHARDS or numbers != set(range(CANONICAL_TRAIN_SHARDS))
            or feed_count != CANONICAL_TRAIN_FEEDS):
        raise ValueError(
            f"Canonical train coverage requires shards 0..{CANONICAL_TRAIN_SHARDS - 1} and "
            f"{CANONICAL_TRAIN_FEEDS:,} feeds; found {len(shards)} shards and {feed_count:,} feeds. "
            "Use --allow-partial-train for synthetic runs."
        )


def _file_stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _training_data_sha256(paths: Sequence[Path], check_stop: Callable[[], None]) -> str:
    """Commit to ordered shard and embedding bytes, including targets and candidate order."""
    manifest = [(path.name, _sha256_file_fast(path, check_stop)) for path in paths]
    return hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode("utf-8")).hexdigest()


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


_PREPARATION_PHASE = "preparing_training_inputs"


def _preparation_marker(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "phase": _PREPARATION_PHASE,
        "stage": args.stage,
        "member": args.member or f"{args.model}_{args.preset}_s{args.seed}",
        "reason": _PREPARATION_PHASE,
        "init_from_raw_live": args.init_from_raw_live,
        "require_nokd_parent": args.require_nokd_parent,
        "ft_strict_chrono_split": args.ft_strict_chrono_split,
        **{key: getattr(args, key) for key in (
            "ft_max_train_timestamp", "ft_chrono_holdout_min_timestamp", "allow_ft_parent",
            "allow_corpus_transform_mismatch",
        ) if getattr(args, key)},
        **_upgrade_settings(args),
    }


def _read_preparation_marker(path: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    try:
        saved = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    settings = {key: value for key, value in saved.items() if key != "init_from"}
    if settings != _preparation_marker(args):
        return None
    if "init_from" in saved and (not isinstance(saved["init_from"], str) or not Path(saved["init_from"]).is_absolute()):
        return None
    return saved


def _mask_sha256(ids: np.ndarray | None) -> str | None:
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest() if ids is not None else None


def _corpus_cache(
    args: argparse.Namespace, rt: ResolvedRuntimePaths, train_shards: Sequence[Path], check_stop: Callable[[], None],
    *, extra_eval_shards: Sequence[Path] = (),
) -> CorpusHistoryTable:
    _try_enable_local_arrow_overlay()
    import polars as pl

    eval_shards = set(extra_eval_shards)
    for split in ("val", "test"):
        try:
            eval_shards.update(_iter_split_shards(rt, split))
        except FileNotFoundError:
            continue  # Train-only and partial-export runs may have missing splits.

    eval_users: set[int] = set()
    for shard in sorted(eval_shards):
        check_stop()
        users = pl.read_parquet(shard, columns=["user_id"])["user_id"]
        eval_users.update(users.filter(users > 0).unique().to_list())

    return CorpusHistoryTable.load_or_build(
        train_shards, args.corpus_history_cache_dir or (rt.work_dir / "corpus_history"),
        eval_user_ids=sorted(eval_users), partitions=args.corpus_history_partitions, check_stop=check_stop,
        require_cache_hit=args.require_corpus_cache_hit,
    )


def _feature_provenance(
    args: argparse.Namespace, corpus: CorpusHistoryTable | None, teacher: TeacherKDLoader | None, model: nn.Module,
    *, inherited_kd_ancestry: bool | None = False,
) -> dict[str, Any]:
    uses_teacher = (args.teacher_weight > 0.0 or teacher is not None or args.teacher_manifest is not None
                    or args.teacher_flat is not None or args.teacher_parquet_dir is not None)
    return {
        "corpus_history_enabled": corpus is not None,
        "causal_mode": CAUSAL_MODE if corpus is not None else None,
        "corpus_transform_version": CORPUS_TRANSFORM_VERSION if corpus is not None else None,
        "scaling_mode": DEFAULT_SCALING_MODE if corpus is not None else None,
        "corpus_history_table_sha256": corpus.sha256 if corpus is not None else None,
        "teacher_mode": teacher.mode if teacher is not None else "none",
        "teacher_sha256": teacher.sha256 if teacher is not None else None,
        "teacher_manifest_sha256": teacher.manifest_sha256 if teacher is not None else None,
        "has_kd_ancestry": True if uses_teacher else inherited_kd_ancestry,
        **_upgrade_settings(args),
        "n_features": model.plr_encoder.num_features if isinstance(model, TABv2Ranker) else None,
        "eval_overlap_feeds": 0,
    }


def _check_preparation_budget(rt: ResolvedRuntimePaths, stop_flag: threading.Event, process_t0: float) -> None:
    if stop_flag.is_set() or time.monotonic() - process_t0 >= rt.max_chunk_minutes * 60.0:
        raise _PreparationInterruptedError(_PREPARATION_PHASE)


def _run_bench_fp32_vs_fp16(
    args: argparse.Namespace,
    rt: ResolvedRuntimePaths,
    device: torch.device,
) -> dict[str, Any]:
    """End-to-end shard + bucketed collation + step benchmark comparing `fp32` vs `fp16 + GradScaler` (`Sol P1-4`)."""
    _corpus_enabled(args, rt)
    rt.work_dir.mkdir(parents=True, exist_ok=True)
    bf = max(1, int(args.batch_feeds))
    n_steps = max(1, int(args.bench_steps))
    n_warmup = 2
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    shard_cand: Path | None = None
    if args.dry_run_parquet is not None:
        p = Path(args.dry_run_parquet)
        matches = [p] if p.is_file() else sorted(p.parent.glob(p.name))
        if matches:
            shard_cand = matches[0]
            _require_train_shard(shard_cand, rt)
        else:
            raise FileNotFoundError(f"--dry-run-parquet not found: {p}")
    else:
        try:
            shard_cand = _iter_split_shards(rt, "train")[0]
        except FileNotFoundError:
            shard_cand = None

    parquet_read_sec = 0.0
    prefetch_bank_sec = 0.0
    collate_ms_per_batch = 0.0
    bench_batches: list[dict[str, torch.Tensor]] = []
    source_kind = "synthetic"
    n_bench_feeds = 0

    if shard_cand is not None:
        source_kind = str(shard_cand)
        want_feeds = max(bf * (n_warmup + n_steps), bf * 4)
        bench_max_h = int(args.dry_run_max_hist) if args.dry_run_max_hist is not None else (256 if device.type == "cuda" else 32)
        bench_max_c = int(args.dry_run_max_cand) if args.dry_run_max_cand is not None else (304 if device.type == "cuda" else 32)
        eval_fids_bench = _load_verified_eval_feeds(
            rt.eval_exclude_feeds, allow_synthetic=bool(args.allow_synthetic_eval_mask),
        )
        _require_train_shard(shard_cand, rt, discovered=args.dry_run_parquet is None)
        t_pq0 = time.perf_counter()
        _preflight_train_sources([shard_cand], eval_fids_bench, None, lambda: None)
        rows = _read_parquet_rows(shard_cand, n_rows=want_feeds, include_target=True)
        parquet_read_sec = time.perf_counter() - t_pq0
        n_bench_feeds = len(rows)

        mm = _resolve_sibling_memmap(shard_cand)
        if not args.allow_missing_memmap and mm is not None:
            validate_embedding_memmap(mm)
        bank = None
        if mm is not None:
            t_pre0 = time.perf_counter()
            with PersistentInt8EmbeddingStore(mm) as st_mm:
                bank = st_mm.prefetch_rows(rows, max_hist_len=bench_max_h, max_cand_len=bench_max_c)
            prefetch_bank_sec = time.perf_counter() - t_pre0

        row_batches = build_deterministic_shard_batches(
            rows,
            batch_feeds=bf,
            seed=int(args.seed),
            epoch=0,
            shard_idx=0,
            use_length_bucketing=not bool(args.no_length_bucket),
            max_hist_len=bench_max_h,
            max_cand_len=bench_max_c,
        )
        t_col0 = time.perf_counter()
        for k_idx in range(n_warmup + n_steps):
            b_rows = row_batches[k_idx % len(row_batches)]
            bench_batches.append(
                collate_raw_avito_parquet_rows(
                    b_rows, emb_memmap=bank, max_hist_len=bench_max_h, max_cand_len=bench_max_c, device=device,
                    validate_cold_indicators=args.cold_pos_weight != 1.0,
                )
            )
        collate_ms_per_batch = ((time.perf_counter() - t_col0) * 1000.0) / float(len(bench_batches))
        del rows, bank
    else:
        g = torch.Generator().manual_seed(int(args.seed))
        h_len = 128 if device.type == "cuda" else 24
        m_len = 128 if device.type == "cuda" else 24
        targets = torch.zeros((bf, m_len), dtype=torch.float32, device=device)
        targets[:, 0] = 1.0
        syn_batch = {
            "cand_item_id": torch.arange(1, bf * m_len + 1, dtype=torch.int32, device=device).view(bf, m_len),
            "cand_f": torch.rand((bf, m_len, 5), generator=g).to(device),
            "cand_emb": torch.randn((bf, m_len, 128), generator=g).to(device),
            "cand_cat": torch.randint(0, 54, (bf, m_len), generator=g).to(device),
            "cand_mask": torch.ones((bf, m_len), dtype=torch.bool, device=device),
            "cand_pos": torch.full((bf, m_len), -1, dtype=torch.int32, device=device),
            "targets": targets,
            "user_emb": torch.randn((bf, 128), generator=g).to(device),
            "hist_item_id": torch.arange(1, bf * h_len + 1, dtype=torch.int32, device=device).view(bf, h_len),
            "hist_emb": torch.randn((bf, h_len, 128), generator=g).to(device),
            "hist_cat": torch.randint(0, 54, (bf, h_len), generator=g).to(device),
            "hist_event_type": torch.randint(0, 11, (bf, h_len), generator=g).to(device),
            "hist_event_source": torch.randint(0, 31, (bf, h_len), generator=g).to(device),
            "hist_mask": torch.ones((bf, h_len), dtype=torch.bool, device=device),
        }
        bench_batches = [syn_batch for _ in range(n_warmup + n_steps)]

    results: dict[str, Any] = {}
    n_params = 0
    total_batches_epoch = math.ceil(CANONICAL_TRAIN_FEEDS / float(bf))
    shard_io_epoch_sec = (
        (parquet_read_sec + prefetch_bank_sec) * (float(CANONICAL_TRAIN_FEEDS) / float(max(1, n_bench_feeds)))
        if n_bench_feeds > 0
        else 0.0
    )

    for mode in ("fp32", "fp16"):
        torch.manual_seed(int(args.seed))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model, _ = build_model(args.model, args.preset, **_model_upgrade_settings(args))
        model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if isinstance(model, TABv2Ranker):
            b0 = bench_batches[0]
            with torch.no_grad():
                cont, _, _, _ = model.build_continuous_features(
                    b0["cand_f"],
                    b0["cand_emb"],
                    b0["user_emb"],
                    b0["cand_mask"],
                    cand_cat=b0.get("cand_cat"),
                    cand_item_id=b0.get("cand_item_id"),
                    hist_emb=b0.get("hist_emb"),
                    hist_cat=b0.get("hist_cat"),
                    hist_event_type=b0.get("hist_event_type"),
                    hist_item_id=b0.get("hist_item_id"),
                    hist_mask=b0.get("hist_mask"),
                )
                model.plr_encoder.fit_quantiles(cont, mask=b0["cand_mask"])
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
        use_fp16_cuda = device.type == "cuda" and mode == "fp16"
        amp_en = mode == "fp16" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_cuda)
        ema = DenseOnlyEMA(model, decay=float(args.ema_decay))
        model.train()

        t0 = time.perf_counter()
        for s_idx in range(n_warmup + n_steps):
            if s_idx == n_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

            cb = bench_batches[s_idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(autocast_dev, dtype=torch.float16, enabled=amp_en):
                sc, st = _forward_model(model, cb, return_states=True)
            loss = _compute_batch_loss(
                args.loss, sc, cb, st["cand_embs_unit"], model=model, cold_pos_weight=args.cold_pos_weight,
            )
            if use_fp16_cuda:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            _optimizer_step_with_scaler(
                model=model,
                optimizer=opt,
                scaler=scaler,
                scheduler=None,
                ema=ema,
                use_fp16_cuda=use_fp16_cuda,
                micro_in_accum=1,
                target_accum=1,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_sec = (time.perf_counter() - t0) / float(n_steps)
        e2e_batch_sec = step_sec + (collate_ms_per_batch / 1000.0)
        proj_epoch_hours = (shard_io_epoch_sec + e2e_batch_sec * float(total_batches_epoch)) / 3600.0
        results[f"{mode}_sec_per_step"] = round(step_sec, 5)
        results[f"{mode}_projected_epoch_hours"] = round(proj_epoch_hours, 3)
        if device.type == "cuda":
            results[f"{mode}_peak_cuda_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)

        del model, opt, ema
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fp32_s = max(1e-9, float(results["fp32_sec_per_step"]))
    fp16_s = max(1e-9, float(results["fp16_sec_per_step"]))
    rec = "fp32" if fp32_s <= fp16_s else "fp16"
    payload = {
        "mode": "bench_fp32_vs_fp16",
        "exit_code": 0,
        "source": source_kind,
        "device": str(device),
        "cuda_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "model": args.model,
        "preset": args.preset,
        "batch_feeds": bf,
        "length_bucketed": not bool(args.no_length_bucket),
        "n_params": int(n_params),
        "bench_steps": n_steps,
        "parquet_read_sec": round(parquet_read_sec, 4),
        "prefetch_bank_sec": round(prefetch_bank_sec, 4),
        "collate_ms_per_batch": round(collate_ms_per_batch, 3),
        **results,
        "fp16_over_fp32_ratio": round(fp16_s / fp32_s, 3),
        "recommended_dtype": rec,
        "peak_rss_mb": round(get_current_rss_bytes(peak=True) / (1024**2), 2),
    }
    (rt.work_dir / "bench_fp32_vs_fp16.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def _run_dry_run_parquet(
    args: argparse.Namespace,
    rt: ResolvedRuntimePaths,
    device: torch.device,
    *,
    process_t0: float,
    stop_flag: threading.Event,
    resources: ExitStack,
) -> dict[str, Any]:
    """Execute full 3-step train -> atomic save -> reload parity -> EMA eval -> g148 export smoke."""
    use_corpus = _corpus_enabled(args, rt)
    shard_path = Path(args.dry_run_parquet)
    if not shard_path.is_file():
        matches = sorted(shard_path.parent.glob(shard_path.name))
        if not matches:
            raise FileNotFoundError(f"--dry-run-parquet not found: {shard_path}")
        shard_path = matches[0]

    is_stage1_train_shard = args.stage == "train"
    if is_stage1_train_shard:
        _require_train_shard(shard_path, rt)
    rt.work_dir.mkdir(parents=True, exist_ok=True)
    emb_path = _resolve_sibling_memmap(shard_path)
    if not args.allow_missing_memmap:
        validate_embedding_memmap(emb_path)

    eff_stage = args.stage
    if eff_stage == "val_es_ft":
        if rt.val_es_feeds is None and not bool(args.allow_unverified_val_es_complement):
            raise ValueError(
                "--stage val_es_ft requires --val-es-feeds <lastval_3607.txt> so non-LASTVAL feeds never enter FT "
                "(pass --allow-unverified-val-es-complement ONLY in synthetic unit tests)"
            )
        if args.init_from is None and not bool(args.allow_scratch_val_es_ft):
            raise ValueError(
                "--stage val_es_ft requires --init-from <stage1_ckpt.pt> "
                "(pass --allow-scratch-val-es-ft ONLY in synthetic unit tests)"
            )

    want_usable = max(10, int(args.dry_run_steps) * int(args.batch_feeds) + 6)
    val_es_fids_dry = _load_id_file(rt.val_es_feeds) if rt.val_es_feeds is not None else None

    eval_fids = _load_verified_eval_feeds(
        rt.eval_exclude_feeds, allow_synthetic=bool(args.allow_synthetic_eval_mask),
    )
    ft_split = None
    if is_stage1_train_shard:
        eval_uids = np.zeros(0, dtype=np.int64)
        # A tainted smoke-test shard is an error, even beyond the sampled rows.
        _preflight_train_sources([shard_path], eval_fids, None, lambda: None)
        usable = _read_parquet_rows(shard_path, n_rows=want_usable, include_target=True)
    else:
        extra_uids = _load_id_file(rt.eval_exclude_users) if rt.eval_exclude_users else np.empty(0, dtype=np.int64)
        eval_uids, selected_ft_ids, ft_split = _audit_ft_split(
            [shard_path], eval_fids, val_es_fids_dry, extra_uids, strict=args.ft_strict_chrono_split,
            check_stop=lambda: _check_preparation_budget(rt, stop_flag, process_t0),
            max_train_timestamp=args.ft_max_train_timestamp,
            chrono_holdout_min_timestamp=args.ft_chrono_holdout_min_timestamp,
        )
        if selected_ft_ids is not None:
            val_es_fids_dry = selected_ft_ids
        usable = _read_filtered_val_es_rows(
            shard_path, eval_fids=eval_fids, eval_uids=eval_uids,
            val_es_fids=val_es_fids_dry, max_rows=want_usable,
        )
    if len(usable) < 4:
        raise RuntimeError(f"Too few non-EVAL usable feeds ({len(usable)}) in dry-run slice of {shard_path}")
    n_tr = min(len(usable) - 2, max(int(args.dry_run_steps) * int(args.batch_feeds), 3))
    train_rows = usable[:n_tr]
    eval_rows = _strip_labels_for_inference(usable[n_tr:n_tr + 2])
    gc.collect()

    fw = assert_eval_firewall(
        train_feed_ids=[int(r["feed_id"]) for r in train_rows],
        train_user_ids=[int(r["user_id"]) for r in train_rows],
        eval_feed_ids=eval_fids,
        eval_user_ids=eval_uids,
    )

    def check_stop() -> None:
        _check_preparation_budget(rt, stop_flag, process_t0)

    teacher = _open_teacher(args, rt, resources, check_stop)
    if teacher is not None and not is_stage1_train_shard:
        raise ValueError("An OOF teacher can only supervise raw train feeds")
    corpus = None
    corpus_split = "train" if is_stage1_train_shard else "val"
    if use_corpus:
        try:
            corpus_shards = _iter_split_shards(rt, "train")
        except FileNotFoundError:
            if not is_stage1_train_shard:
                raise
            corpus_shards = [shard_path]
        for path in corpus_shards:
            _require_train_shard(path, rt, discovered=True)
        _preflight_train_sources(corpus_shards, eval_fids, None, check_stop)
        corpus = _corpus_cache(
            args, rt, corpus_shards, check_stop,
            extra_eval_shards=() if is_stage1_train_shard else (shard_path,),
        )
    if teacher is not None:
        teacher.align_feeds(
            [r["feed_id"] for r in train_rows], [r["item_id"] for r in train_rows],
            user_ids=[r["user_id"] for r in train_rows],
        )

    bf = max(1, int(args.batch_feeds))
    dry_max_hist = (
        int(args.dry_run_max_hist) if args.dry_run_max_hist is not None else (256 if device.type == "cuda" else 24)
    )
    dry_max_cand = (
        int(args.dry_run_max_cand) if args.dry_run_max_cand is not None else (304 if device.type == "cuda" else 24)
    )

    dry_bank: ShardEmbeddingBank | None = None
    if emb_path is not None:
        with PersistentInt8EmbeddingStore(emb_path) as store:
            dry_bank = store.prefetch_rows(
                [*train_rows, *eval_rows],
                max_hist_len=dry_max_hist,
                max_cand_len=dry_max_cand,
            )

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    model, _ = build_model(
        args.model, args.preset, n_tabular_features=65 if corpus else 49, **_model_upgrade_settings(args),
    )
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    eff_dtype, amp_enabled, use_fp16_cuda, amp_dtype = resolve_runtime_dtype(
        args.dtype, device, args.preset, cpu_bf16=bool(args.cpu_bf16)
    )
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=min(1, int(args.warmup_steps)),
        total_steps=max(2, int(args.dry_run_steps)),
        min_lr_ratio=float(args.min_lr_ratio),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_cuda)
    ema = DenseOnlyEMA(model, decay=float(args.ema_decay))
    ckpt_mgr = ChunkedCheckpointManager(
        rt.ckpt_dir,
        max_chunk_minutes=rt.max_chunk_minutes,
        max_ckpt_mb=float(args.max_ckpt_mb),
        start_monotonic=process_t0,
    )

    init_meta = _warm_start(args, ckpt_mgr, model, ema) if args.init_from is not None else None
    provenance = _feature_provenance(
        args, corpus, teacher, model,
        inherited_kd_ancestry=init_meta["has_kd_ancestry"] if init_meta is not None else False,
    )
    plr_fitted_cands = _maybe_fit_plr_quantiles_from_rows(
        model,
        train_rows,
        emb_src=dry_bank,
        device=device,
        min_feeds=len(train_rows),
        chunk_feeds=bf,
        max_hist_len=dry_max_hist,
        max_cand_len=dry_max_cand,
        corpus_history=corpus,
        corpus_split=corpus_split,
    )

    losses: list[float] = []
    model.train()
    for step_idx in range(int(args.dry_run_steps)):
        st = (step_idx * bf) % len(train_rows)
        batch_rows = train_rows[st : st + bf] or train_rows[:bf]
        collated = collate_raw_avito_parquet_rows(
            batch_rows,
            emb_memmap=dry_bank,
            max_hist_len=dry_max_hist,
            max_cand_len=dry_max_cand,
            device=device,
            corpus_history=corpus,
            corpus_split=corpus_split,
            validate_cold_indicators=args.cold_pos_weight != 1.0,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(autocast_dev, dtype=amp_dtype, enabled=amp_enabled):
            scores, states = _forward_model(model, collated, return_states=True)
        loss = _compute_training_loss(
            args, scores, collated, states["cand_embs_unit"], model, batch_rows, teacher,
            candidate_states=states.get("x_c_out"),
        )
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError(f"Non-finite loss at dry-run step {step_idx}: {loss.item()}")

        if use_fp16_cuda:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        _optimizer_step_with_scaler(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            ema=ema,
            use_fp16_cuda=use_fp16_cuda,
            micro_in_accum=1,
            target_accum=1,
        )
        losses.append(float(loss.detach().item()))
        del collated, scores, states, loss

    model.zero_grad(set_to_none=True)
    gc.collect()
    ckpt_path = ckpt_mgr.save_atomic(
        model=model,
        optimizer=optimizer,
        scaler=scaler if use_fp16_cuda else None,
        scheduler=scheduler,
        ema=ema,
        step=int(args.dry_run_steps),
        epoch=0,
        feed_cursor=len(train_rows),
        status="COMPLETED",
        extra={
            "diagnostic": True,
            "has_kd_ancestry": provenance["has_kd_ancestry"],
            "feature_provenance": provenance,
            "ft_chrono_split": ft_split,
            "init_from": init_meta,
            "quantiles_fitted": _quantiles_fitted(model),
            "stage": eff_stage,
            "model": args.model,
            "preset": args.preset,
            "loss": args.loss,
            "dtype": eff_dtype,
        },
    )
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3)
    del optimizer, scheduler
    gc.collect()

    with ema.average_parameters(model):
        ref_fids, ref_iids, ref_scores = _score_rows_flat(
            model,
            eval_rows,
            emb_src=dry_bank,
            batch_feeds=bf,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_hist_len=dry_max_hist,
            max_cand_len=dry_max_cand,
            corpus_history=corpus,
            corpus_split=corpus_split,
        )

    del model, ema
    gc.collect()

    reloaded_model, _ = build_model(
        args.model, args.preset, n_tabular_features=65 if corpus else 49, **_model_upgrade_settings(args),
    )
    reloaded_model.to(device)
    reloaded_ema = DenseOnlyEMA(reloaded_model, decay=float(args.ema_decay))
    meta = ckpt_mgr.load_atomic(model=reloaded_model, ema=reloaded_ema)
    if meta["extra"].get("feature_provenance") != provenance:
        raise ValueError("Checkpoint feature provenance mismatch on dry-run reload")

    with reloaded_ema.average_parameters(reloaded_model):
        got_fids, got_iids, got_scores = _score_rows_flat(
            reloaded_model,
            eval_rows,
            emb_src=dry_bank,
            batch_feeds=bf,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_hist_len=dry_max_hist,
            max_cand_len=dry_max_cand,
            corpus_history=corpus,
            corpus_split=corpus_split,
        )

    del reloaded_model, reloaded_ema, dry_bank
    gc.collect()

    np.testing.assert_array_equal(ref_fids, got_fids)
    np.testing.assert_array_equal(ref_iids, got_iids)
    reload_max_diff = float(np.max(np.abs(ref_scores - got_scores))) if len(ref_scores) > 0 else 0.0
    if reload_max_diff != 0.0:
        raise RuntimeError(f"Checkpoint reload parity failed: max_abs_diff={reload_max_diff}")

    member = args.member or f"{args.model}_{args.preset}_s{args.seed}"
    out_pq = rt.export_dir / f"{member}__diagnostic.parquet"
    export_info = export_g148_parquet(got_fids, got_iids, got_scores, out_pq)

    peak_rss_mb = round(get_current_rss_bytes(peak=True) / (1024**2), 2)
    report = {
        "mode": "dry_run_parquet",
        "exit_code": 0,
        "stage": "train" if is_stage1_train_shard else args.stage,
        "model": args.model,
        "preset": args.preset,
        "dtype": eff_dtype,
        "loss": args.loss,
        "n_params": int(n_params),
        **provenance,
        "ft_chrono_split": ft_split,
        "init_from": init_meta,
        "plr_fitted_cands": int(plr_fitted_cands),
        "steps_run": int(args.dry_run_steps),
        "losses": losses,
        "firewall": fw,
        "eval_users_excluded": int(eval_uids.size),
        "checkpoint": str(ckpt_path),
        "checkpoint_size_mb": ckpt_size_mb,
        "max_chunk_minutes": rt.max_chunk_minutes,
        "resumed_feed_cursor": int(meta["feed_cursor"]),
        "reload_max_abs_diff": reload_max_diff,
        "export": export_info,
        "peak_rss_mb": peak_rss_mb,
    }
    (rt.work_dir / "dry_run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def _run_full_streaming(
    args: argparse.Namespace,
    rt: ResolvedRuntimePaths,
    device: torch.device,
    *,
    process_t0: float,
    stop_flag: threading.Event,
    resources: ExitStack,
) -> dict[str, Any]:
    """Production shard-by-shard trainer + SIGTERM/chunk pause + canonical g148 val/test exporter."""
    rt.work_dir.mkdir(parents=True, exist_ok=True)
    prep_marker = rt.work_dir / "prep_resume_marker.json"
    _check_preparation_budget(rt, stop_flag, process_t0)
    use_corpus = _corpus_enabled(args, rt)

    eval_fids = _load_verified_eval_feeds(
        rt.eval_exclude_feeds,
        allow_synthetic=bool(args.allow_synthetic_eval_mask),
    )
    eval_feeds_sha256 = (
        _sha256_file_fast(rt.eval_exclude_feeds)
        if (rt.eval_exclude_feeds is not None and rt.eval_exclude_feeds.is_file())
        else ""
    )
    val_es_fids = _load_id_file(rt.val_es_feeds) if rt.val_es_feeds is not None else None

    if args.stage == "val_es_ft":
        if val_es_fids is None and not bool(args.allow_unverified_val_es_complement):
            raise ValueError(
                "--stage val_es_ft requires --val-es-feeds <lastval_3607.txt> so the 25 non-LASTVAL feeds never "
                "enter Stage-2 FT (pass --allow-unverified-val-es-complement ONLY in synthetic unit tests)"
            )
        train_shards = _iter_split_shards(rt, "val")
    else:
        train_shards = _iter_split_shards(rt, "train")

    raw_total_feeds = sum(_parquet_row_count(shard) for shard in train_shards)
    canonical_train = args.stage == "train" and not args.allow_partial_train
    if args.stage == "train":
        for shard in train_shards:
            _require_train_shard(shard, rt, discovered=True)
        if canonical_train:
            _check_canonical_train_coverage(train_shards, raw_total_feeds)
    train_mm = _resolve_sibling_memmap(train_shards[0])
    if not args.allow_missing_memmap:
        validate_embedding_memmap(train_mm)

    # Fail-fast validation of val/test export shards, memmaps, AND canonical feed counts BEFORE GPU training (`Sol P0-5`)!
    export_plan: dict[str, tuple[list[Path], Path | None]] = {}
    if not args.no_export:
        for split_name in ("val", "test"):
            try:
                sp_shards = _iter_split_shards(rt, split_name)
            except FileNotFoundError:
                if args.allow_partial_export:
                    continue
                raise
            sp_mm = _resolve_sibling_memmap(sp_shards[0])
            if not args.allow_missing_memmap:
                validate_embedding_memmap(sp_mm)
            if not args.allow_partial_export:
                split_feeds = sum(_parquet_row_count(sh) for sh in sp_shards)
                expected_feeds = CANONICAL_G148_COUNTS[split_name][1]
                if split_feeds != expected_feeds:
                    raise ValueError(
                        f"Export preflight failed for split={split_name!r}: discovered {len(sp_shards)} shards "
                        f"with {split_feeds} feeds, expected {expected_feeds} canonical feeds "
                        "(pass --allow-partial-export ONLY in synthetic unit tests)"
                    )
            export_plan[split_name] = (sp_shards, sp_mm)
        if not export_plan:
            raise FileNotFoundError("Export enabled (`not --no-export`), but neither `val` nor `test` shards were found")
        if not rt.diagnostic and set(export_plan) != {"val", "test"}:
            raise FileNotFoundError(
                f"Export preflight requires both 'val' and 'test' splits, found only {sorted(export_plan.keys())}"
            )

    def check_stop() -> None:
        _check_preparation_budget(rt, stop_flag, process_t0)

    training_files = list(train_shards)
    if train_mm is not None:
        training_files.append(train_mm)
        train_mm_meta = train_mm.with_name("data.meta")
        if train_mm_meta.is_file():
            training_files.append(train_mm_meta)
    training_stamps = {path: _file_stamp(path) for path in training_files}
    ft_split = None
    ft_train_fids = val_es_fids
    eval_uids = np.empty(0, dtype=np.int64)
    if args.stage == "val_es_ft":
        extra_uids = _load_id_file(rt.eval_exclude_users) if rt.eval_exclude_users else eval_uids
        eval_uids, selected_ft_ids, ft_split = _audit_ft_split(
            train_shards, eval_fids, val_es_fids, extra_uids, strict=args.ft_strict_chrono_split,
            check_stop=check_stop, max_train_timestamp=args.ft_max_train_timestamp,
            chrono_holdout_min_timestamp=args.ft_chrono_holdout_min_timestamp,
        )
        if selected_ft_ids is not None:
            ft_train_fids = selected_ft_ids
    teacher = _open_teacher(args, rt, resources, check_stop)
    corpus = None
    corpus_split = "train" if args.stage == "train" else "val"
    if args.stage == "train":
        _preflight_train_sources(train_shards, eval_fids, teacher, check_stop, canonical=canonical_train)
    if teacher is not None:
        teacher.release_mapped_pages()
    if use_corpus:
        corpus_shards = train_shards if args.stage == "train" else _iter_split_shards(rt, "train")
        if args.stage != "train":
            for shard in corpus_shards:
                _require_train_shard(shard, rt, discovered=True)
            if not args.allow_partial_train:
                _check_canonical_train_coverage(corpus_shards, sum(_parquet_row_count(path) for path in corpus_shards))
            _preflight_train_sources(corpus_shards, eval_fids, None, check_stop, canonical=not args.allow_partial_train)
        corpus = _corpus_cache(args, rt, corpus_shards, check_stop)

    bf = max(1, int(args.batch_feeds))
    accum = max(1, int(args.grad_accum))
    training_data_sha256 = _training_data_sha256(training_files, check_stop)
    if any(_file_stamp(path) != stamp for path, stamp in training_stamps.items()):
        raise ValueError("Training inputs changed during preparation")
    denom_feeds = (
        int(np.unique(ft_train_fids).size)
        if (args.stage == "val_es_ft" and ft_train_fids is not None)
        else max(1, raw_total_feeds)
    )
    if args.max_steps is not None:
        est_total_steps = int(args.max_steps)
    else:
        est_total_steps = max(1, math.ceil((denom_feeds * int(args.epochs)) / float(bf * accum)))

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    model, _ = build_model(
        args.model, args.preset, n_tabular_features=65 if corpus else 49, **_model_upgrade_settings(args),
    )
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    provenance = _feature_provenance(args, corpus, teacher, model)

    eff_dtype, amp_enabled, use_fp16_cuda, amp_dtype = resolve_runtime_dtype(
        args.dtype, device, args.preset, cpu_bf16=bool(args.cpu_bf16)
    )
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    resume_inputs = {
        "training_data_sha256": training_data_sha256,
        "eval_feeds_sha256": eval_feeds_sha256,
        "eval_feed_ids_sha256": _mask_sha256(eval_fids),
        "eval_user_ids_sha256": _mask_sha256(eval_uids),
        "val_es_feed_ids_sha256": _mask_sha256(val_es_fids),
        "feature_provenance": provenance,
        "ft_chrono_split": ft_split,
        "dtype": eff_dtype,
        "batching_version": 1,
        **_upgrade_settings(args),
        **{key: getattr(args, key) for key in (
            "seed", "model", "preset", "batch_feeds", "grad_accum", "no_length_bucket",
            "loss", "allow_missing_teacher_feeds", "plr_fit_feeds",
            "lr", "weight_decay", "warmup_steps", "min_lr_ratio", "ema_decay", "epochs", "max_steps",
        )},
    }

    def validate_resume(extra: dict[str, Any]) -> None:
        if extra.get("stage") != args.stage or extra.get("diagnostic") is not rt.diagnostic:
            raise ValueError(f"Checkpoint stage/provenance mismatch on --resume for {args.stage}")
        if args.stage == "train":
            _check_trainonly_lineage(extra, diagnostic=rt.diagnostic)
        prior = extra.get("resume_inputs")
        if not isinstance(prior, dict):
            raise ValueError("Checkpoint is missing ordered input provenance for --resume")
        prior_provenance = prior.get("feature_provenance")
        if isinstance(prior_provenance, dict):
            # Ancestry comes from the verified checkpoint and is absent from older runs.
            prior = {**prior, "feature_provenance": {
                **prior_provenance, "has_kd_ancestry": provenance["has_kd_ancestry"],
            }}
        differences = sorted(key for key in resume_inputs.keys() | prior.keys()
                             if prior.get(key) != resume_inputs.get(key))
        if differences:
            raise ValueError(f"Input configuration changed on --resume: {', '.join(differences)}")
        if type(extra.get("quantiles_fitted")) is not bool:
            raise ValueError("Checkpoint is missing quantiles_fitted for --resume")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=int(args.warmup_steps),
        total_steps=est_total_steps,
        min_lr_ratio=float(args.min_lr_ratio),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_cuda)
    ema = DenseOnlyEMA(model, decay=float(args.ema_decay))
    ckpt_mgr = ChunkedCheckpointManager(
        rt.ckpt_dir,
        max_chunk_minutes=rt.max_chunk_minutes,
        max_ckpt_mb=float(args.max_ckpt_mb),
        start_monotonic=process_t0,
    )

    export_reserve_min = max(0.0, float(args.export_reserve_minutes))

    def _hard_pause() -> bool:
        return stop_flag.is_set() or ckpt_mgr.should_stop_for_chunk_budget()

    def _pilot_budget_reached() -> bool:
        return bool(args.export_on_budget_stop) and (ckpt_mgr.remaining_minutes() <= export_reserve_min)

    def _should_stop_training() -> bool:
        return _hard_pause() or _pilot_budget_reached()

    start_epoch = 0
    step = 0
    resume_cursor = 0
    init_meta: dict[str, Any] | None = None
    ckpt_extra: dict[str, Any] = {}
    has_existing_ckpt = False

    if rt.resume:
        meta = ckpt_mgr.load_atomic(
            model=model,
            optimizer=optimizer,
            scaler=scaler if use_fp16_cuda else None,
            scheduler=scheduler,
            ema=ema,
            require_nokd_parent=args.require_nokd_parent,
            validate_extra=validate_resume,
        )
        if provenance["has_kd_ancestry"] is not True:
            provenance["has_kd_ancestry"] = meta["has_kd_ancestry"]
        ckpt_extra = dict(meta["extra"])
        if ckpt_extra["quantiles_fitted"] != _quantiles_fitted(model):
            raise ValueError("Checkpoint quantiles_fitted disagrees with the PLR buffer")
        start_epoch = int(meta["epoch"])
        step = int(meta["step"])
        resume_cursor = int(meta["feed_cursor"])
        has_existing_ckpt = True
        prep_marker.unlink(missing_ok=True)
    elif args.init_from is not None:
        init_meta = _warm_start(args, ckpt_mgr, model, ema)
        if provenance["has_kd_ancestry"] is not True:
            provenance["has_kd_ancestry"] = init_meta["has_kd_ancestry"]
        if init_meta.get("source_diagnostic") and not rt.diagnostic:
            raise ValueError("Diagnostic checkpoint ancestry requires diagnostic output")
    elif args.stage == "val_es_ft" and not args.allow_scratch_val_es_ft:
        raise ValueError("--stage val_es_ft requires --init-from <stage1_ckpt.pt> or --resume")

    quantiles_fitted = _quantiles_fitted(model)
    persisted_quantiles_fitted = ckpt_extra.get("quantiles_fitted", quantiles_fitted)
    restored_step = step
    committed_epoch = start_epoch
    committed_cursor = resume_cursor
    committed_feeds_seen = int(ckpt_extra.get("train_feeds_seen", 0))
    committed_shards_seen: set[int] = {int(x) for x in ckpt_extra.get("train_shards_list", [])}
    committed_min_ts: int | None = (
        int(ckpt_extra["min_train_timestamp"]) if ckpt_extra.get("min_train_timestamp") is not None else None
    )
    committed_max_ts: int | None = (
        int(ckpt_extra["max_train_timestamp"]) if ckpt_extra.get("max_train_timestamp") is not None else None
    )
    if init_meta is None and ckpt_extra.get("init_from") is not None:
        init_meta = ckpt_extra["init_from"]
    committed_rng = snapshot_rng_states()

    training_lineage = "trainonly" if args.stage == "train" else "val_es_ft"

    def _make_ckpt_extra() -> dict[str, Any]:
        return {
            "stage": args.stage,
            "training_lineage": training_lineage,
            "diagnostic": rt.diagnostic,
            "quantiles_fitted": quantiles_fitted,
            "resume_inputs": resume_inputs,
            "model": args.model,
            "preset": args.preset,
            "loss": args.loss,
            "dtype": eff_dtype,
            "seed": int(args.seed),
            "train_feeds_seen": int(committed_feeds_seen),
            "train_shards_list": sorted(committed_shards_seen),
            "min_train_timestamp": committed_min_ts,
            "max_train_timestamp": committed_max_ts,
            "init_from": init_meta,
            "ft_chrono_split": ft_split,
            "has_kd_ancestry": provenance["has_kd_ancestry"],
            "feature_provenance": provenance,
            "allow_missing_teacher_feeds": args.allow_missing_teacher_feeds,
        }

    def _save_checkpoint(**state: Any) -> None:
        ckpt_mgr.save_atomic(
            model=model, optimizer=optimizer, scaler=scaler if use_fp16_cuda else None,
            scheduler=scheduler, ema=ema, **state,
        )
        prep_marker.unlink(missing_ok=True)

    def _cutoff_receipt(
        run_mode: str, member_name: str, exp_dict: Mapping[str, Any], run_id: str | None = None,
    ) -> dict[str, Any]:
        val_exp = exp_dict.get("val")
        test_exp = exp_dict.get("test")
        return {
            "run_id": run_id,
            "training_data_sha256": training_data_sha256,
            "training_lineage": training_lineage,
            "diagnostic": rt.diagnostic,
            "quantiles_fitted": quantiles_fitted,
            "init_from": init_meta,
            "ft_chrono_split": ft_split,
            "mode": run_mode,
            "stage": args.stage,
            "member": member_name,
            "model": args.model,
            "preset": args.preset,
            "seed": int(args.seed),
            "dtype": eff_dtype,
            "loss": args.loss,
            "n_params": int(n_params),
            "train_shards": int(len(committed_shards_seen)),
            "train_shards_total": int(len(train_shards)),
            "train_feeds_seen": int(committed_feeds_seen),
            "train_feeds_total": int(denom_feeds),
            "train_steps": int(step),
            "epoch_fraction": round(float(committed_feeds_seen) / float(max(1, denom_feeds)), 6),
            "min_train_timestamp": committed_min_ts,
            "max_train_timestamp": committed_max_ts,
            "eval_feeds_count": int(eval_fids.size),
            "eval_feeds_sha256": eval_feeds_sha256,
            **provenance,
            "train_split_path": str(train_shards[0].parent),
            "val_export_filename": Path(val_exp["parquet_path"]).name if val_exp is not None else None,
            "val_rows": int(val_exp["n_rows"]) if val_exp is not None else None,
            "val_feeds": int(val_exp["n_feeds"]) if val_exp is not None else None,
            "val_sha256": str(val_exp["sha256"]) if val_exp is not None else None,
            "test_export_filename": Path(test_exp["parquet_path"]).name if test_exp is not None else None,
            "test_rows": int(test_exp["n_rows"]) if test_exp is not None else None,
            "test_feeds": int(test_exp["n_feeds"]) if test_exp is not None else None,
            "test_sha256": str(test_exp["sha256"]) if test_exp is not None else None,
            "exports": dict(exp_dict),
            "elapsed_minutes": round(ckpt_mgr.elapsed_minutes(), 4),
            "max_chunk_minutes": rt.max_chunk_minutes,
            "export_reserve_minutes": export_reserve_min,
        }

    optimizer.zero_grad(set_to_none=True)
    micro_in_accum = 0
    pending_feeds = 0
    pending_shards: set[int] = set()
    pending_min_ts: int | None = None
    pending_max_ts: int | None = None

    stopped_for_hard_pause = False
    stopped_for_pilot_export = False
    reached_max_steps = args.max_steps is not None and step >= int(args.max_steps)
    use_bucketing = not bool(args.no_length_bucket)

    def _discard_uncommitted_accum_and_rewind_rng() -> None:
        nonlocal micro_in_accum, pending_feeds, pending_min_ts, pending_max_ts
        if micro_in_accum > 0:
            optimizer.zero_grad(set_to_none=True)
            micro_in_accum = 0
            pending_feeds = 0
            pending_shards.clear()
            pending_min_ts = None
            pending_max_ts = None
            restore_rng_states(committed_rng)

    def _commit_pending_stats() -> None:
        nonlocal committed_feeds_seen, committed_min_ts, committed_max_ts, pending_feeds, pending_min_ts, pending_max_ts
        committed_feeds_seen += pending_feeds
        committed_shards_seen.update(pending_shards)
        if pending_min_ts is not None:
            committed_min_ts = pending_min_ts if committed_min_ts is None else min(committed_min_ts, pending_min_ts)
        if pending_max_ts is not None:
            committed_max_ts = pending_max_ts if committed_max_ts is None else max(committed_max_ts, pending_max_ts)
        pending_feeds = 0
        pending_shards.clear()
        pending_min_ts = None
        pending_max_ts = None

    def _save_pause_ckpt_if_needed() -> None:
        nonlocal has_existing_ckpt, persisted_quantiles_fitted
        advanced = (step > restored_step) or (committed_epoch > start_epoch) or (committed_cursor > resume_cursor)
        # Keep the last committed cursor and persist any newly fitted PLR bins.
        if advanced or not has_existing_ckpt or quantiles_fitted != persisted_quantiles_fitted:
            _save_checkpoint(
                step=step,
                epoch=committed_epoch,
                feed_cursor=committed_cursor,
                status="PARTIAL_RESUME",
                extra=_make_ckpt_extra(),
            )
            has_existing_ckpt = True
            persisted_quantiles_fitted = quantiles_fitted

    store_ctx = PersistentInt8EmbeddingStore(train_mm) if train_mm is not None else nullcontext(None)
    with store_ctx as emb_store:
        if not reached_max_steps and start_epoch < int(args.epochs):
            for epoch in range(start_epoch, int(args.epochs)):
                global_cursor = 0
                if epoch > start_epoch and micro_in_accum == 0:
                    committed_epoch = epoch
                    committed_cursor = 0
                cursor_at_accum_start = committed_cursor if epoch == committed_epoch else 0

                for shard_idx, shard_path in enumerate(train_shards):
                    if _should_stop_training():
                        is_hard = _hard_pause()
                        _discard_uncommitted_accum_and_rewind_rng()
                        stopped_for_hard_pause = is_hard
                        stopped_for_pilot_export = not is_hard
                        _save_pause_ckpt_if_needed()
                        break

                    if _file_stamp(shard_path) != training_stamps[shard_path]:
                        raise ValueError(f"Training shard changed during training: {shard_path}")
                    if epoch == start_epoch and global_cursor < resume_cursor and args.stage == "train":
                        n_sh = _parquet_row_count(shard_path)
                        if global_cursor + n_sh <= resume_cursor:
                            global_cursor += n_sh
                            continue

                    if args.stage == "val_es_ft":
                        rows = _read_filtered_val_es_rows(
                            shard_path,
                            eval_fids=eval_fids,
                            eval_uids=eval_uids,
                            val_es_fids=ft_train_fids,
                        )
                    else:
                        rows = _read_parquet_rows(shard_path, include_target=True)

                    assert_eval_firewall(
                        train_feed_ids=[int(r["feed_id"]) for r in rows],
                        train_user_ids=[int(r["user_id"]) for r in rows],
                        eval_feed_ids=eval_fids,
                        eval_user_ids=eval_uids,
                    )

                    if len(rows) == 0:
                        del rows
                        continue

                    if epoch == start_epoch and global_cursor + len(rows) <= resume_cursor:
                        global_cursor += len(rows)
                        del rows
                        continue

                    shard_bank = emb_store.prefetch_rows(rows) if emb_store is not None else None

                    if isinstance(model, TABv2Ranker) and not quantiles_fitted:
                        _maybe_fit_plr_quantiles_from_rows(
                            model,
                            rows,
                            emb_src=shard_bank,
                            device=device,
                            min_feeds=max(2048, int(args.plr_fit_feeds)),
                            chunk_feeds=max(bf, 64),
                            corpus_history=corpus,
                            corpus_split=corpus_split,
                        )
                        quantiles_fitted = _quantiles_fitted(model)
                        if not quantiles_fitted:
                            raise RuntimeError("Cannot train TABv2 before fitting PLR quantiles")
                        committed_rng = snapshot_rng_states()

                    shard_batches = build_deterministic_shard_batches(
                        rows,
                        batch_feeds=bf,
                        seed=int(args.seed),
                        epoch=epoch,
                        shard_idx=shard_idx,
                        use_length_bucketing=use_bucketing,
                    )

                    model.train()
                    for chunk_rows in shard_batches:
                        chunk_len = len(chunk_rows)
                        if epoch == start_epoch and global_cursor < resume_cursor:
                            if global_cursor + chunk_len <= resume_cursor:
                                global_cursor += chunk_len
                                continue
                            skip_k = resume_cursor - global_cursor
                            chunk_rows = chunk_rows[skip_k:]
                            global_cursor += skip_k
                            if micro_in_accum == 0:
                                cursor_at_accum_start = max(committed_cursor, global_cursor)

                        if _should_stop_training():
                            is_hard = _hard_pause()
                            _discard_uncommitted_accum_and_rewind_rng()
                            stopped_for_hard_pause = is_hard
                            stopped_for_pilot_export = not is_hard
                            _save_pause_ckpt_if_needed()
                            break

                        collated = collate_raw_avito_parquet_rows(
                            chunk_rows, emb_memmap=shard_bank, device=device,
                            corpus_history=corpus, corpus_split=corpus_split,
                            validate_cold_indicators=args.cold_pos_weight != 1.0,
                        )
                        with torch.amp.autocast(autocast_dev, dtype=amp_dtype, enabled=amp_enabled):
                            scores, states = _forward_model(model, collated, return_states=True)
                        loss = _compute_training_loss(
                            args, scores, collated, states["cand_embs_unit"], model, chunk_rows, teacher,
                            candidate_states=states.get("x_c_out"),
                        ) / float(accum)

                        if use_fp16_cuda:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()

                        micro_in_accum += 1
                        global_cursor += len(chunk_rows)
                        pending_feeds += len(chunk_rows)
                        pending_shards.add(shard_idx)
                        for r_item in chunk_rows:
                            ts_val = r_item.get("timestamp")
                            if ts_val is not None:
                                ts_i = int(ts_val)
                                pending_min_ts = ts_i if pending_min_ts is None else min(pending_min_ts, ts_i)
                                pending_max_ts = ts_i if pending_max_ts is None else max(pending_max_ts, ts_i)
                        del collated, scores, states, loss

                        if micro_in_accum >= accum:
                            did_step = _optimizer_step_with_scaler(
                                model=model,
                                optimizer=optimizer,
                                scaler=scaler,
                                scheduler=scheduler,
                                ema=ema,
                                use_fp16_cuda=use_fp16_cuda,
                                micro_in_accum=micro_in_accum,
                                target_accum=accum,
                            )
                            micro_in_accum = 0
                            if did_step:
                                step += 1
                            committed_epoch = epoch
                            committed_cursor = max(committed_cursor if epoch == start_epoch else 0, global_cursor)
                            cursor_at_accum_start = committed_cursor
                            _commit_pending_stats()
                            committed_rng = snapshot_rng_states()

                            if did_step and args.save_every_steps > 0 and (step % int(args.save_every_steps)) == 0:
                                _save_checkpoint(
                                    step=step,
                                    epoch=committed_epoch,
                                    feed_cursor=committed_cursor,
                                    status="PARTIAL_RESUME",
                                    extra=_make_ckpt_extra(),
                                )
                                has_existing_ckpt = True

                            reached_max_steps = args.max_steps is not None and step >= int(args.max_steps)
                            if _should_stop_training() or reached_max_steps:
                                if reached_max_steps:
                                    _save_checkpoint(
                                        step=step,
                                        epoch=committed_epoch,
                                        feed_cursor=committed_cursor,
                                        status="COMPLETED" if args.no_export else "PARTIAL_RESUME",
                                        extra=_make_ckpt_extra(),
                                    )
                                    has_existing_ckpt = True
                                else:
                                    is_hard = _hard_pause()
                                    stopped_for_hard_pause = is_hard
                                    stopped_for_pilot_export = not is_hard
                                    _save_pause_ckpt_if_needed()
                                break

                    del shard_batches, rows, shard_bank
                    gc.collect()
                    if stopped_for_hard_pause or stopped_for_pilot_export or reached_max_steps:
                        break

                if not stopped_for_hard_pause and not stopped_for_pilot_export and not reached_max_steps:
                    if micro_in_accum > 0:
                        did_step = _optimizer_step_with_scaler(
                            model=model,
                            optimizer=optimizer,
                            scaler=scaler,
                            scheduler=scheduler,
                            ema=ema,
                            use_fp16_cuda=use_fp16_cuda,
                            micro_in_accum=micro_in_accum,
                            target_accum=accum,
                        )
                        micro_in_accum = 0
                        if did_step:
                            step += 1
                        _commit_pending_stats()
                    committed_epoch = epoch + 1
                    committed_cursor = 0
                    cursor_at_accum_start = 0
                    committed_rng = snapshot_rng_states()

                    reached_max_steps = args.max_steps is not None and step >= int(args.max_steps)
                    if reached_max_steps or _should_stop_training():
                        if reached_max_steps:
                            _save_checkpoint(
                                step=step,
                                epoch=committed_epoch,
                                feed_cursor=0,
                                status="COMPLETED" if args.no_export else "PARTIAL_RESUME",
                                extra=_make_ckpt_extra(),
                            )
                            has_existing_ckpt = True
                        else:
                            is_hard = _hard_pause()
                            stopped_for_hard_pause = is_hard
                            stopped_for_pilot_export = not is_hard
                            _save_pause_ckpt_if_needed()
                else:
                    _discard_uncommitted_accum_and_rewind_rng()

                if stopped_for_hard_pause or stopped_for_pilot_export or reached_max_steps:
                    break

    if stopped_for_hard_pause or (stopped_for_pilot_export and step == 0):
        return {
            "mode": "partial_chunk_stop",
            "reason": "no_optimizer_steps" if step == 0 else "training_budget",
            "exit_code": int(args.chunk_stop_exit_code),
            "dtype": eff_dtype,
            "step": step,
            "epoch": committed_epoch,
            "feed_cursor": committed_cursor,
            "n_params": n_params,
            "max_chunk_minutes": rt.max_chunk_minutes,
        }

    if step == 0:
        raise RuntimeError("Training completed without an optimizer step")

    final_epoch_for_ckpt = committed_epoch if (reached_max_steps or stopped_for_pilot_export) else int(args.epochs)
    final_cursor_for_ckpt = committed_cursor if (reached_max_steps or stopped_for_pilot_export) else 0
    member = args.member or f"{args.model}_{args.preset}_s{args.seed}"

    # Check hard pause BEFORE export (`Sol P0-2`): save `PARTIAL_RESUME` (NEVER `COMPLETED`!) so next lease exports cleanly!
    if not args.no_export and _hard_pause():
        if not stopped_for_pilot_export:
            _save_checkpoint(
                step=step,
                epoch=final_epoch_for_ckpt,
                feed_cursor=final_cursor_for_ckpt,
                status="PARTIAL_RESUME",
                extra=_make_ckpt_extra(),
            )
        return {
            "mode": "partial_chunk_stop",
            "exit_code": int(args.chunk_stop_exit_code),
            "reason": "pre_export_budget",
            "dtype": eff_dtype,
            "step": step,
            "epoch": final_epoch_for_ckpt,
            "feed_cursor": final_cursor_for_ckpt,
            "n_params": n_params,
            "max_chunk_minutes": rt.max_chunk_minutes,
        }

    if args.no_export:
        final_status = "PARTIAL_RESUME" if stopped_for_pilot_export else "COMPLETED"
        _save_checkpoint(
            step=step,
            epoch=final_epoch_for_ckpt,
            feed_cursor=final_cursor_for_ckpt,
            status=final_status,
            extra=_make_ckpt_extra(),
        )
        final_ckpt = ckpt_mgr.current_path(rt.ckpt_dir)
        ckpt_size_mb = round(final_ckpt.stat().st_size / (1024.0 * 1024.0), 3) if final_ckpt.is_file() else 0.0
        run_mode = "completed_budget_pilot" if stopped_for_pilot_export else "completed"
        receipt_path = rt.work_dir / "train_cutoff_receipt.json"
        _write_receipt(receipt_path, _cutoff_receipt(run_mode, member, {}))
        summary_no_exp = {
            "mode": run_mode,
            "exit_code": 0,
            "stage": args.stage,
            "model": args.model,
            "preset": args.preset,
            "dtype": eff_dtype,
            "loss": args.loss,
            "n_params": int(n_params),
            **provenance,
            "steps": step,
            "training_data_sha256": training_data_sha256,
            "training_lineage": training_lineage,
            "diagnostic": rt.diagnostic,
            "train_feeds_seen": committed_feeds_seen,
            "init_from": init_meta,
            "ft_chrono_split": ft_split,
            "checkpoint_size_mb": ckpt_size_mb,
            "max_chunk_minutes": rt.max_chunk_minutes,
            "receipt_path": str(receipt_path),
            "exports": {},
        }
        (rt.work_dir / "run_summary.json").write_text(json.dumps(summary_no_exp, indent=2) + "\n", encoding="utf-8", newline="\n")
        return summary_no_exp

    # Save `PARTIAL_RESUME` BEFORE export (`Sol P0-2`) so any mid-export stop NEVER leaves a stale `COMPLETED` manifest!
    if not stopped_for_pilot_export:
        _save_checkpoint(
            step=step,
            epoch=final_epoch_for_ckpt,
            feed_cursor=final_cursor_for_ckpt,
            status="PARTIAL_RESUME",
            extra=_make_ckpt_extra(),
        )

    # `HVZ_RE` (`hvz_lib.py:51`) strictly expects `__trainonly__`, `__ft__`, or `__final__`!
    tag_suffix = "trainonly" if args.stage == "train" else "ft"
    exports: dict[str, Any] = {}
    run_mode = "completed_budget_pilot" if stopped_for_pilot_export else "completed"
    prediction_names = {split: f"{member}__{tag_suffix}__{split}.parquet" for split in export_plan}
    current_export_split = "val"

    def check_publish_budget() -> None:
        if _hard_pause():
            raise _ExportInterruptedError("pre_publish_budget")

    try:
        with atomic_export_generation(rt.export_dir, list(prediction_names.values()), check_stop=check_publish_budget) as (
            staging, generation,
        ):
            with ema.average_parameters(model):
                for split_name, (sp_shards, sp_mm) in export_plan.items():
                    current_export_split = split_name
                    if _hard_pause():
                        raise _ExportInterruptedError(f"pre_{split_name}_export_budget")
                    all_f, all_i, all_s = [], [], []
                    sp_ctx = PersistentInt8EmbeddingStore(sp_mm) if sp_mm is not None else nullcontext(None)
                    with sp_ctx as sp_store:
                        for sh in sp_shards:
                            if _hard_pause():
                                raise _ExportInterruptedError(f"mid_{split_name}_shard_loop")
                            sh_rows = _read_parquet_rows(sh, include_target=False)
                            if _hard_pause():
                                raise _ExportInterruptedError(f"post_read_{split_name}_shard")
                            sh_bank = sp_store.prefetch_rows(sh_rows) if sp_store is not None else None
                            f_np, i_np, s_np = _score_rows_flat(
                                model,
                                sh_rows,
                                emb_src=sh_bank,
                                batch_feeds=max(bf, 32),
                                device=device,
                                amp_enabled=amp_enabled,
                                amp_dtype=amp_dtype,
                                should_stop_fn=_hard_pause,
                                corpus_history=corpus,
                                corpus_split=split_name,
                            )
                            all_f.append(f_np)
                            all_i.append(i_np)
                            all_s.append(s_np)
                            del sh_rows, sh_bank
                            gc.collect()

                    if _hard_pause():
                        raise _ExportInterruptedError(f"pre_write_{split_name}_parquet")

                    exp_rows, exp_feeds = (
                        (None, None) if args.allow_partial_export else CANONICAL_G148_COUNTS.get(split_name, (None, None))
                    )
                    out_pq = staging / prediction_names[split_name]
                    exports[split_name] = export_g148_parquet(
                        np.concatenate(all_f) if all_f else np.zeros(0, dtype=np.int32),
                        np.concatenate(all_i) if all_i else np.zeros(0, dtype=np.int32),
                        np.concatenate(all_s) if all_s else np.zeros(0, dtype=np.float32),
                        out_pq,
                        expected_rows=exp_rows,
                        expected_feeds=exp_feeds,
                    )
                    exports[split_name].update(parquet_path=str(generation / out_pq.name),
                                               sha_path=str(generation / "SHA256SUMS.txt"))
            check_publish_budget()
            if not rt.diagnostic and set(exports) != {"val", "test"}:
                raise ValueError("Production export requires both val and test predictions")
            receipt = _cutoff_receipt(run_mode, member, exports, generation.name)
            _write_receipt(staging / "train_cutoff_receipt.json", receipt)
    except _ExportInterruptedError as exc:
        return {
            "mode": "partial_chunk_stop",
            "exit_code": int(args.chunk_stop_exit_code),
            "reason": str(exc) or f"mid_{current_export_split}_export_stop",
            "dtype": eff_dtype,
            "step": step,
            "epoch": final_epoch_for_ckpt,
            "feed_cursor": final_cursor_for_ckpt,
            "n_params": n_params,
            "max_chunk_minutes": rt.max_chunk_minutes,
        }

    if not stopped_for_pilot_export:
        _save_checkpoint(
            step=step,
            epoch=final_epoch_for_ckpt,
            feed_cursor=final_cursor_for_ckpt,
            status="COMPLETED",
            extra=_make_ckpt_extra(),
        )

    final_ckpt = ckpt_mgr.current_path(rt.ckpt_dir)
    ckpt_size_mb = round(final_ckpt.stat().st_size / (1024.0 * 1024.0), 3) if final_ckpt.is_file() else 0.0
    receipt_path = rt.work_dir / "train_cutoff_receipt.json"
    _write_receipt(receipt_path, receipt)

    summary = {
        "mode": run_mode,
        "exit_code": 0,
        "stage": args.stage,
        "model": args.model,
        "preset": args.preset,
        "dtype": eff_dtype,
        "loss": args.loss,
        "n_params": int(n_params),
        **provenance,
        "steps": step,
        "training_data_sha256": training_data_sha256,
        "training_lineage": training_lineage,
        "diagnostic": rt.diagnostic,
        "train_feeds_seen": committed_feeds_seen,
        "init_from": init_meta,
        "ft_chrono_split": ft_split,
        "checkpoint_size_mb": ckpt_size_mb,
        "max_chunk_minutes": rt.max_chunk_minutes,
        "receipt_path": str(generation / "train_cutoff_receipt.json"),
        "export_generation": str(generation),
        "exports": exports,
    }
    (rt.work_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def _parse_cold_pos_weight(value: str) -> float:
    weight = float(value)
    if not 1e-6 <= weight <= 1e6:
        raise argparse.ArgumentTypeError("must be a finite multiplier in [1e-6, 1e6]")
    return weight


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Turnkey streaming GPU trainer for Tesla V100 & RTX 5060 Ti")
    p.add_argument("--stage", choices=("train", "val_es_ft"), default="train")
    p.add_argument("--model", choices=("unified_hstu_tab", "tab_v2"), default="tab_v2")
    p.add_argument("--preset", choices=("5060ti_m1", "v100_full"), default="v100_full")
    p.add_argument(
        "--dtype",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="Compute dtype: auto -> fp32 on sm_70 V100 / v100_full / CPU, bf16 on sm_80+/sm_120",
    )
    p.add_argument("--bench-fp32-vs-fp16", action="store_true", help="Run end-to-end FP32 vs FP16 train-shard benchmark")
    p.add_argument("--bench-steps", type=int, default=10)
    p.add_argument("--loss", choices=("ovn", "softclone_c93", "gated_softclone_c93"), default="softclone_c93")
    p.add_argument("--no-dedup-topk", dest="dedup_topk", action="store_false", help="Use legacy event-level Top-K")
    p.add_argument("--no-match-sink", dest="use_no_match_sink", action="store_false", help="Disable the attention sink")
    p.add_argument(
        "--no-within-cat-pctrank", dest="use_within_cat_pctrank", action="store_false", default=True,
        help="Disable TABv2 within-category percentile ranks and cosine tail unwarping",
    )
    p.add_argument(
        "--no-clone-cluster", dest="use_clone_cluster", action="store_false", default=True,
        help="Disable TABv2 same-category clone cluster features",
    )
    p.add_argument(
        "--no-shortterm-richness", dest="use_shortterm_richness", action="store_false", default=True,
        help="Disable TABv2 deduplicated short-term intent and history richness features",
    )
    p.add_argument("--cold-pos-weight", type=_parse_cold_pos_weight, default=1.0,
                   help="Loss weight multiplier for cold clicks in [1e-6, 1e6]")
    p.add_argument("--zero-corpus-control", action="store_true", help="Zero the 16 corpus inputs before the 65-wide PLR")
    p.add_argument("--disable-corpus-history", "--no-corpus-history", action="store_true",
                   help="Use the legacy 49-feature TABv2")
    p.add_argument("--corpus-history-cache-dir", type=Path, default=None, help="Defaults to WORK_DIR/corpus_history")
    p.add_argument("--corpus-history-partitions", type=int, help="Number of disk-backed corpus partitions")
    p.add_argument("--require-corpus-cache-hit", action="store_true",
                   help="Require the exact verified corpus cache generation and forbid rebuilding")
    teacher_input = p.add_mutually_exclusive_group()
    teacher_input.add_argument("--teacher-flat", type=Path, help="Package 2 raw OOF logits (.npy)")
    teacher_input.add_argument("--teacher-parquet-dir", type=Path, help="OOF shards with feed_id, item_id, score")
    p.add_argument("--teacher-feeds", type=Path, help="Native feed_id, cand_off, M parquet index for --teacher-flat")
    p.add_argument("--teacher-items", type=Path, help="Flat candidate item IDs (.npy) for --teacher-flat")
    p.add_argument("--teacher-manifest", type=Path, help="Package 2 producer manifest for --teacher-flat")
    p.add_argument("--allow-unverified-teacher", action="store_true", help="Allow missing flat manifest in synthetic tests")
    p.add_argument("--teacher-weight", type=float, default=None, help="Defaults to 0.25 with a teacher, 0.0 otherwise")
    p.add_argument(
        "--kd-mode", choices=("direct", "directed-aux"),
        help="Defaults to directed-aux with a TABv2 teacher, direct otherwise",
    )
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--allow-missing-teacher-feeds", action="store_true", help="Skip KD for feeds with incomplete OOF keys")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=None, help="Output dir (defaults to $GPUHUB_OUT if set)")
    p.add_argument("--ckpt-dir", type=Path, default=None, help="Checkpoint dir (defaults to $GPUHUB_CKPT if set)")
    p.add_argument("--init-from", type=Path, default=None, help="Warm-start from a checkpoint's exported weights")
    p.add_argument("--init-from-raw-live", action="store_true", help="Warm-start from the checkpoint's live weights")
    p.add_argument("--require-nokd-parent", action="store_true",
                   help="Require verified NoKD ancestry on --init-from or --resume")
    p.add_argument("--allow-corpus-transform-mismatch", action="store_true",
                   help="Allow missing or mismatched corpus provenance on warm start and refit PLR bins")
    p.add_argument("--allow-ft-parent", action="store_true", help="Permit warm start from an existing FT checkpoint")
    p.add_argument("--ft-strict-chrono-split", action="store_true", help="Require FT train timestamps before EVAL holdout")
    p.add_argument("--ft-max-train-timestamp", type=int, default=0,
                   help="Use eligible FT feeds strictly before this Unix timestamp (0 disables the cutoff)")
    p.add_argument("--ft-chrono-holdout-min-timestamp", type=int, default=0,
                   help="Audit sealed EVAL feeds at or after this Unix timestamp (0 audits all sealed feeds)")
    p.add_argument("--eval-exclude-feeds", type=Path, default=None)
    p.add_argument("--eval-exclude-users", type=Path, default=None)
    p.add_argument("--val-es-feeds", type=Path, default=None, help="Required positive LASTVAL feed allowlist for val_es_ft")
    p.add_argument("--allow-synthetic-eval-mask", action="store_true", help="Allow custom EVAL masks in unit tests")
    p.add_argument("--allow-missing-memmap", action="store_true", help="Allow missing data.memmap in unit tests")
    p.add_argument("--allow-scratch-val-es-ft", action="store_true", help="Allow scratch val_es_ft in unit tests")
    p.add_argument(
        "--allow-unverified-val-es-complement",
        action="store_true",
        help="Allow val \\ EVAL complement without --val-es-feeds in synthetic unit tests",
    )
    p.add_argument("--max-chunk-minutes", type=float, default=195.0)
    p.add_argument("--chunk-stop-exit-code", type=int, default=76, help="Non-zero exit code (1..125) on graceful pause")
    p.add_argument(
        "--export-on-budget-stop",
        action="store_true",
        help="Single-window pilot mode: cleanly stop training at export reserve, export val+test + receipt, exit 0",
    )
    p.add_argument(
        "--export-reserve-minutes",
        type=float,
        default=18.0,
        help="Minutes reserved before soft chunk deadline for EMA val+test export in --export-on-budget-stop mode",
    )
    p.add_argument("--max-ckpt-mb", type=float, default=450.0, help="Hard checkpoint size cap (< 500 MB ci_bridge)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-export", action="store_true", help="Skip full val/test export after training")
    p.add_argument("--allow-partial-train", action="store_true", help="Allow noncanonical training shards in synthetic tests")
    p.add_argument("--allow-partial-export", action="store_true", help="Allow synthetic test splits with custom counts")
    p.add_argument("--no-length-bucket", action="store_true", help="Disable deterministic within-shard (M, H) bucketing")
    p.add_argument("--dry-run-parquet", type=Path, default=None)
    p.add_argument("--dry-run-steps", type=int, default=3)
    p.add_argument("--dry-run-max-hist", type=int, default=None)
    p.add_argument("--dry-run-max-cand", type=int, default=None)
    p.add_argument("--plr-fit-feeds", type=int, default=2048)
    p.add_argument("--batch-feeds", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=3e-4)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--member", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--max-rss-gib", type=float, default=21.0)
    p.add_argument("--vram-fraction", type=float, default=0.72)
    p.add_argument("--num-threads", type=int, default=6)
    p.add_argument("--cpu-bf16", action="store_true", help="Enable CPU BF16 autocast (off by default to save RAM)")
    return p


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    external_stop_event: threading.Event | None = None,
    process_t0: float | None = None,
) -> dict[str, Any]:
    effective_t0 = _MODULE_IMPORT_T0 if process_t0 is None else float(process_t0)
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.bench_fp32_vs_fp16 and (args.init_from is not None or args.require_nokd_parent):
        raise ValueError("--bench-fp32-vs-fp16 does not support --init-from or --require-nokd-parent")
    has_teacher = args.teacher_flat is not None or args.teacher_parquet_dir is not None
    flat_index = (args.teacher_feeds is not None, args.teacher_items is not None)
    if (args.teacher_flat is not None and not all(flat_index)) or (args.teacher_flat is None and any(flat_index)):
        parser.error("--teacher-flat requires both --teacher-feeds and --teacher-items")
    if args.teacher_flat is None and (args.teacher_manifest is not None or args.allow_unverified_teacher):
        parser.error("--teacher-manifest and --allow-unverified-teacher require --teacher-flat")
    if args.member is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.member) is None:
        parser.error("--member must be a filename-safe identifier")
    if args.teacher_weight is None:
        args.teacher_weight = 0.25 if has_teacher else 0.0
    if args.kd_mode is None:
        args.kd_mode = "directed-aux" if has_teacher and args.model == "tab_v2" else "direct"
    if args.kd_mode == "directed-aux" and args.model != "tab_v2":
        parser.error("--kd-mode directed-aux requires --model tab_v2")
    if not 0.0 <= args.teacher_weight <= 1.0 or (args.teacher_weight != 0.0 and not has_teacher):
        parser.error("--teacher-weight must be in [0, 1] and requires a teacher when nonzero")
    if args.zero_corpus_control and (
        args.model != "tab_v2" or args.disable_corpus_history or args.bench_fp32_vs_fp16
    ):
        parser.error("--zero-corpus-control requires a corpus-enabled 65-feature TABv2 run")
    if min(args.ft_max_train_timestamp, args.ft_chrono_holdout_min_timestamp) < 0:
        parser.error("FT timestamp cutoffs must be nonnegative Unix timestamps")
    for name in ("ft_strict_chrono_split", "ft_max_train_timestamp", "ft_chrono_holdout_min_timestamp", "allow_ft_parent"):
        if getattr(args, name) and args.stage != "val_es_ft":
            parser.error(f"--{name.replace('_', '-')} requires --stage val_es_ft")
    if not math.isfinite(args.kd_temp) or not (1e-2 <= args.kd_temp <= 1e3):
        parser.error("--kd-temp must be finite and within [1e-2, 1e3]")
    if has_teacher and (args.stage != "train" or args.bench_fp32_vs_fp16):
        parser.error("OOF teachers are supported for train runs only")
    if args.stage == "train" and args.eval_exclude_users is not None:
        parser.error("--eval-exclude-users is unsupported with --stage train")
    exit_rc = int(args.chunk_stop_exit_code)
    if exit_rc < 1 or exit_rc > 125:
        raise ValueError(
            f"--chunk-stop-exit-code MUST be in 1..125 (got {exit_rc}); "
            "0 means success and >=126/256 collides with shell signal exit codes or wraps mod 256 on Linux"
        )
    if float(args.export_reserve_minutes) < 0.0:
        raise ValueError(f"--export-reserve-minutes must be >= 0, got {args.export_reserve_minutes}")

    rt = resolve_gpuhub_runtime(args, env=env)
    standalone_diagnostic = args.dry_run_parquet is not None or args.bench_fp32_vs_fp16
    if rt.resume and standalone_diagnostic:
        parser.error("--resume requires the full trainer")
    if rt.resume and args.init_from is not None:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.init_from is None and not rt.resume:
        if args.init_from_raw_live:
            parser.error("--init-from-raw-live requires --init-from")
        if args.require_nokd_parent:
            parser.error("--require-nokd-parent requires --init-from or --resume")

    if args.init_from is not None and args.init_from.is_dir():
        args.init_from = ChunkedCheckpointManager.current_path(args.init_from)
    diagnostic = (standalone_diagnostic or args.allow_unverified_teacher
                  or args.allow_partial_export or args.allow_partial_train)
    if not diagnostic and args.stage == "val_es_ft" and args.init_from is not None:
        parent, _ = ChunkedCheckpointManager.read_verified_checkpoint(
            args.init_from, require_nokd_parent=args.require_nokd_parent,
        )
        parent_extra = parent.get("extra", {})
        _validate_init_lineage(args, parent_extra)
        diagnostic = parent_extra.get("diagnostic") is True
        del parent
    if diagnostic:
        diagnostics = rt.work_dir / "diagnostics"
        rt = dataclass_replace(rt, work_dir=diagnostics, ckpt_dir=diagnostics / "checkpoints",
                               export_dir=diagnostics / "predictions", diagnostic=True)
    prep_marker = rt.work_dir / "prep_resume_marker.json"
    if rt.resume:
        try:
            checkpoint = ChunkedCheckpointManager.current_path(rt.ckpt_dir)
            checkpoint_exists = checkpoint.is_file()
            if checkpoint_exists:
                manifest = ChunkedCheckpointManager.manifest_path(checkpoint)
                if not manifest.is_file():
                    raise FileNotFoundError(f"--resume requires {manifest}")
            elif args.require_nokd_parent:
                raise FileNotFoundError(checkpoint)
        except FileNotFoundError as exc:
            if args.require_nokd_parent:
                raise ValueError("--resume with --require-nokd-parent requires an existing checkpoint; "
                                 "refusing to start from scratch") from exc
            raise
        if not checkpoint_exists:
            saved = _read_preparation_marker(prep_marker, args)
            if saved is None:
                raise FileNotFoundError(f"--resume requires {checkpoint} or a matching {prep_marker}")
            rt = dataclass_replace(rt, resume=False)
            if "init_from" in saved:
                args.init_from = Path(saved["init_from"])
    stop_flag = external_stop_event if external_stop_event is not None else threading.Event()

    prev_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _sig_handler(_signum: int, _frame: Any) -> None:
            stop_flag.set()

        for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGINT", None)):
            if sig is not None:
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _sig_handler)
                except (OSError, ValueError):
                    pass

    safety = apply_host_safety(
        max_rss_gib=float(args.max_rss_gib),
        vram_fraction=float(args.vram_fraction),
        num_threads=int(args.num_threads),
        is_windows_shared_host=(sys.platform == "win32"),
        on_pressure=lambda _gib: stop_flag.set(),
    )
    try:
        if args.device == "auto":
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(args.device)

        if args.bench_fp32_vs_fp16:
            res = _run_bench_fp32_vs_fp16(args, rt, dev)
        else:
            with ExitStack() as resources:
                run = _run_dry_run_parquet if args.dry_run_parquet is not None else _run_full_streaming
                try:
                    res = run(args, rt, dev, process_t0=effective_t0, stop_flag=stop_flag, resources=resources)
                except _PreparationInterruptedError as exc:
                    if not standalone_diagnostic and not ChunkedCheckpointManager.current_path(rt.ckpt_dir).is_file():
                        marker = _preparation_marker(args)
                        if args.init_from is not None:
                            marker["init_from"] = str(args.init_from.resolve())
                        _write_receipt(prep_marker, marker)
                    res = {"mode": "partial_chunk_stop", "exit_code": exit_rc, "reason": str(exc)}
        print(json.dumps(res), flush=True)
        return res
    finally:
        safety.stop()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass


if __name__ == "__main__":
    result_payload = run_cli(process_t0=_MODULE_IMPORT_T0)
    sys.exit(int(result_payload.get("exit_code", 0)))
