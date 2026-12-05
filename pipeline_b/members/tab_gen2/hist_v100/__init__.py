"""Turnkey GPU Handoff Package for rtx5060ti-matvey (16 GB BF16) and tesla-v100 (32 GB FP16)."""

from .gated_softclone_loss import gated_per_pos_softclone_ovn_loss
from .safety_guards import (
    SafetyHandle,
    apply_host_safety,
    assert_eval_firewall,
    cuda_supports_native_bf16,
    detect_linux_cgroup_v2_limits,
    export_g148_parquet,
    get_current_rss_bytes,
    read_linux_cgroup_v2_memory_usage_bytes,
    resolve_linux_process_cgroup_v2_dir,
)
from .tab_v2_matchblock import (
    ModernT56MatchBlock,
    PeriodicPLREncoder,
    TABv2Config,
    TABv2Ranker,
)
from .unified_hstu_tab import (
    ChunkedCheckpointManager,
    DenseOnlyEMA,
    HeavyTailPreBasis,
    PersistentInt8EmbeddingStore,
    PureRMSNorm,
    ShardEmbeddingBank,
    UnifiedHSTUTabConfig,
    UnifiedHSTUTabRanker,
    collate_raw_avito_parquet_rows,
    per_pos_softclone_ovn_loss,
    validate_embedding_memmap,
)

__all__ = [
    "ChunkedCheckpointManager",
    "DenseOnlyEMA",
    "HeavyTailPreBasis",
    "ModernT56MatchBlock",
    "PeriodicPLREncoder",
    "PersistentInt8EmbeddingStore",
    "PureRMSNorm",
    "SafetyHandle",
    "ShardEmbeddingBank",
    "TABv2Config",
    "TABv2Ranker",
    "UnifiedHSTUTabConfig",
    "UnifiedHSTUTabRanker",
    "apply_host_safety",
    "assert_eval_firewall",
    "collate_raw_avito_parquet_rows",
    "cuda_supports_native_bf16",
    "detect_linux_cgroup_v2_limits",
    "export_g148_parquet",
    "gated_per_pos_softclone_ovn_loss",
    "get_current_rss_bytes",
    "per_pos_softclone_ovn_loss",
    "read_linux_cgroup_v2_memory_usage_bytes",
    "resolve_linux_process_cgroup_v2_dir",
    "validate_embedding_memmap",
]
