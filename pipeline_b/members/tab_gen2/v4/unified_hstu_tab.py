"""Unified-HSTU-Tab sequence-tabular ranker, SoftClone-OvN loss, DenseOnlyEMA, and V100 chunk checkpointing.

Designed for:
- Machine 1 (`rtx5060ti-matvey`, 16 GB Blackwell sm_120): `preset_5060ti_m1()` (`d_model=128, L=4, H=4, bf16`)
- Machine 2 (`tesla-v100`, 32 GB Volta sm_70): `preset_v100_full()` (`d_model=256, L=8, H=8, fp16 + GradScaler`)

Key invariants:
- Pure `RMSNorm` (`0` BatchNorm layers anywhere), zero Triton / FlashAttention dependencies.
- `HeavyTailPreBasis`: strict FP32 bijection on f1..f5 (`core + sign(z)*log1p(clamp(|z|-6, min=0))`,
  missing flags before clipping, `-log1p(-clip(f, 0, 1-1e-5))`, `(f2 == 0)`), bounded in FP16 even at +-FLT_MAX.
- Strict block-causal `[H<=256; M<=304]` attention: `max |dX_H / dX_C| === 0.0`.
- Odd layers (1,3,5,7): strict FP32 `QK-RMSNorm` Softmax attention.
- Even layers (2,4,6,8): strict FP32 pointwise signed SiLU `HSTU` attention (`F.silu(logits) / valid_len`).
- Zero `wide(dense)` linear shortcut, zero `within_cat` z-scores.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .safety_guards import _as_1d_int64, _sync_directory
else:
    from safety_guards import _as_1d_int64, _sync_directory


@dataclass
class UnifiedHSTUTabConfig:
    """Architecture and precision configuration for UnifiedHSTUTabRanker."""

    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 768
    max_hist_len: int = 256
    max_cand_len: int = 304
    emb_dim: int = 128
    num_event_types: int = 12      # 0..10 valid Avito event types + 11 pad
    num_event_sources: int = 33    # 0..31 valid event sources + 32 pad
    num_categories: int = 56       # 0..54 valid/unknown categories + 55 pad
    num_sid_clusters: int = 258    # 0..255 Spherical K-Means + 256 no-emb + 257 pad
    cat_emb_dim: int = 16
    event_emb_dim: int = 12
    sid_emb_dim: int = 16
    causal_tab_dim: int = 3        # (ih_tr_n_full, ih_tr_et5_10, corpus_prev)
    dropout: float = 0.08
    rms_eps: float = 1e-6
    amp_dtype: str = "fp16"        # "fp16" | "bf16" | "fp32"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.amp_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError(f"amp_dtype must be 'fp16', 'bf16', or 'fp32', got {self.amp_dtype!r}")

    @classmethod
    def preset_5060ti_m1(cls) -> UnifiedHSTUTabConfig:
        """Fast full-history M1 wind-tunnel config for RTX 5060 Ti 16 GB (Blackwell BF16)."""
        return cls(
            d_model=128,
            n_layers=4,
            n_heads=4,
            ffn_hidden=384,
            dropout=0.05,
            amp_dtype="bf16",
        )

    @classmethod
    def preset_v100_full(cls) -> UnifiedHSTUTabConfig:
        """Full-scale orthogonal LeftLeg spine config for Tesla V100 32 GB (default FP32 per #724: 1.8x faster than FP16)."""
        return cls(
            d_model=256,
            n_layers=8,
            n_heads=8,
            ffn_hidden=768,
            dropout=0.08,
            amp_dtype="fp32",
        )

    def torch_amp_dtype(self) -> torch.dtype:
        if self.amp_dtype == "fp16":
            return torch.float16
        if self.amp_dtype == "bf16":
            return torch.bfloat16
        return torch.float32


class PureRMSNorm(nn.Module):
    """Strict-FP32 variance RMSNorm safe on Volta sm_70 FP16 (never overflows x^2 at |x| > 256)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            rms_inv = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = x_f32 * rms_inv * self.weight.float()
        return normed.to(orig_dtype)


class HeavyTailPreBasis(nn.Module):
    """Strict-FP32 lossless heavy-tail basis for candidate dense signals f1..f5.

    Produces 31 bounded FP32 channels per candidate (ZERO clip-at-6 information loss,
    ZERO within-category z-scores):
      1. f_core (5): clamp(f_clean, -6, +6)
      2. f_tail (5): sign(f_clean) * log1p(clamp(|f_clean| - 6, min=0))
      3. missing_flags (5): 1.0 where ~isfinite(f_raw), flagged BEFORE clipping/imputation
      4. f_unwarp (5): -log1p(-clip(f_clean, 0, 1 - 1e-5))
      5. f2_is_zero (1): 1.0 where finite(f2) and (f2 == 0)
      6. z_core (5): within-feed z-score clamped to [-6, +6]
      7. z_tail (5): sign(z) * log1p(clamp(|z| - 6, min=0))
    """

    OUT_DIM: int = 31

    def __init__(self, n_features: int = 5, tail_knot: float = 6.0, unwarp_eps: float = 1e-5) -> None:
        super().__init__()
        if n_features != 5:
            raise ValueError(f"HeavyTailPreBasis expects 5 features (f1..f5), got {n_features}")
        self.n_features = n_features
        self.tail_knot = float(tail_knot)
        self.unwarp_eps = float(unwarp_eps)

    def forward(self, f_raw: torch.Tensor, cand_mask: torch.Tensor | None = None) -> torch.Tensor:
        if f_raw.shape[-1] != self.n_features:
            raise ValueError(f"Expected last dim 5 for f1..f5, got shape {tuple(f_raw.shape)}")

        with torch.amp.autocast(device_type=f_raw.device.type, enabled=False):
            f32 = f_raw.float()
            finite = torch.isfinite(f32)
            if cand_mask is not None:
                valid_slot = cand_mask.bool().unsqueeze(-1)
            else:
                valid_slot = torch.ones_like(finite[:, :, :1], dtype=torch.bool) if f32.ndim == 3 else torch.ones_like(finite[..., :1], dtype=torch.bool)

            valid = finite & valid_slot
            # Flag missing BEFORE clipping or zero-fill; nan_to_num prevents 0 * NaN = NaN in backward.
            missing = ((~finite) & valid_slot).float()
            f_clean = torch.nan_to_num(f32, nan=0.0, posinf=0.0, neginf=0.0) * valid.float()

            knot = self.tail_knot
            f_core = torch.clamp(f_clean, min=-knot, max=knot)
            f_tail = torch.sign(f_clean) * torch.log1p(torch.clamp(f_clean.abs() - knot, min=0.0))

            f_clipped_01 = torch.clamp(f_clean, min=0.0, max=1.0 - self.unwarp_eps)
            f_unwarp = (-torch.log1p(-f_clipped_01)) * valid.float()

            f2_zero = ((f_clean[..., 1:2] == 0.0) & valid[..., 1:2]).float()

            # Within-feed standardization across candidate axis (-2), NEVER within-category.
            # Accumulate the 5-col per-feed mean/variance in float64 so narrow PLR bins see < 1e-15 permutation drift!
            if f32.ndim >= 2:
                valid_d = valid.double()
                f_clean_d = f_clean.double()
                cnt = valid_d.sum(dim=-2, keepdim=True)
                denom_d = cnt.clamp_min(1.0)
                mean_d = f_clean_d.sum(dim=-2, keepdim=True) / denom_d
                centered_d = (f_clean_d - mean_d) * valid_d
                var_d = centered_d.pow(2).sum(dim=-2, keepdim=True) / denom_d
                raw_ratio = (centered_d / torch.sqrt(var_d + 1e-6)).float()
                var_finite = torch.isfinite(var_d) & (var_d < 1e30)
                f_comp_d = (f_core + f_tail).double()
                mean_c = (f_comp_d * valid_d).sum(dim=-2, keepdim=True) / denom_d
                cent_c = (f_comp_d - mean_c) * valid_d
                std_c = torch.sqrt((cent_c.pow(2).sum(dim=-2, keepdim=True) / denom_d) + 1e-6)
                z_fallback = (cent_c / std_c).float()
                z_raw = torch.where(var_finite, torch.nan_to_num(raw_ratio, nan=0.0, posinf=0.0, neginf=0.0), z_fallback)
                z = torch.where(cnt >= 2.0, z_raw * valid.float(), torch.zeros_like(f_clean))
            else:
                z = torch.zeros_like(f_clean)

            z_core = torch.clamp(z, min=-knot, max=knot)
            z_tail = torch.sign(z) * torch.log1p(torch.clamp(z.abs() - knot, min=0.0))

            out = torch.cat([f_core, f_tail, missing, f_unwarp, f2_zero, z_core, z_tail], dim=-1)
            return out * valid_slot.float()


def _safe_l2_normalize_fp32(x: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Strict-FP32 L2 normalization returning exact 0.0 on zero-norm / non-finite / masked rows."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x32 = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        # Scale down extreme inputs before squaring so x32.pow(2) never overflows float32.
        max_abs = x32.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        x_scaled = x32 / max_abs
        norm = torch.sqrt(x_scaled.pow(2).sum(dim=-1, keepdim=True) + (eps * eps))
        has_sig = x32.abs().amax(dim=-1, keepdim=True) > eps
        unit = torch.where(has_sig, x_scaled / norm, torch.zeros_like(x32))
        if mask is not None:
            unit = unit * mask.bool().unsqueeze(-1).float()
        return unit


def _compress_causal_tabular_fp32(x: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    """Strict-FP32 signed log1p + missing flags for optional causal tabular channels."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        valid_slot = cand_mask.bool().unsqueeze(-1)
        finite = torch.isfinite(x32) & valid_slot
        missing = ((~torch.isfinite(x32)) & valid_slot).float()
        clean = torch.nan_to_num(x32, nan=0.0, posinf=0.0, neginf=0.0) * finite.float()
        compressed = torch.sign(clean) * torch.log1p(clean.abs())
        return torch.cat([compressed, missing], dim=-1)


class _HybridAttentionBlock(nn.Module):
    """Single Unified-HSTU-Tab block with 1/sqrt(2*L) residual scaling and zero BatchNorm.

    - Odd 1-based layers (`layer_idx % 2 == 0`): FP32 `QK-RMSNorm` Softmax attention + SwiGLU FFN.
    - Even 1-based layers (`layer_idx % 2 == 1`): FP32 `QK-RMSNorm` pointwise signed SiLU `HSTU`
      attention (`F.silu(logits) / valid_len` gated by `SiLU(u)`) + SwiGLU FFN.
    """

    def __init__(self, cfg: UnifiedHSTUTabConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_hstu_even_layer = (self.layer_idx % 2) == 1
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.res_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))

        self.attn_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.q_norm = PureRMSNorm(self.head_dim, eps=cfg.rms_eps)
        self.k_norm = PureRMSNorm(self.head_dim, eps=cfg.rms_eps)

        if self.is_hstu_even_layer:
            self.uvqk_proj = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        else:
            self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

        self.ffn_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ffn_gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_hidden, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.ffn_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, row_valid: torch.Tensor) -> torch.Tensor:
        """Run one block.

        Args:
            x: ``[B, S, d_model]``
            attn_mask: ``[B, 1, S, S]`` bool block-causal mask (history rows NEVER see candidate cols).
            row_valid: ``[B, S, 1]`` float mask zeroing padded token positions.
        """
        bsz, seq_len, d_model = x.shape
        row_valid = row_valid.bool()
        x = x.masked_fill(~row_valid, 0.0)
        h = self.attn_norm(x)

        if self.is_hstu_even_layer:
            u, v, q, k = self.uvqk_proj(h).chunk(4, dim=-1)
        else:
            q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
            u = None

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        row_has_key = attn_mask.any(dim=-1, keepdim=True)
        kv_valid = attn_mask.any(dim=-2).unsqueeze(-1)
        q = self.q_norm(q.masked_fill(~row_has_key, 0.0))
        k = self.k_norm(k.masked_fill(~kv_valid, 0.0))

        # Strict FP32 attention logits & reductions prevent Volta sm_70 FP16 overflow.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scale = 1.0 / math.sqrt(float(self.head_dim))
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale

            if self.is_hstu_even_layer:
                # masked_fill(0.0) severs autograd edges on forbidden (hist -> cand) entries AND F.silu(0) == 0.
                safe_logits = logits.masked_fill(~attn_mask, 0.0)
                valid_len = attn_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                weights = (F.silu(safe_logits) / valid_len).masked_fill(~attn_mask, 0.0)
            else:
                safe_logits = logits.masked_fill(~attn_mask, -1e9)
                probs = torch.softmax(safe_logits, dim=-1)
                weights = torch.where(row_has_key, probs, torch.zeros_like(probs)).masked_fill(~attn_mask, 0.0)

            v_safe = v.float().masked_fill(~kv_valid, 0.0)
            ctx_f32 = torch.matmul(weights, v_safe)

        if u is not None:
            u = u.masked_fill(~row_valid, 0.0)
            ctx_flat_f32 = ctx_f32.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            ctx = (ctx_flat_f32 * F.silu(u.float())).clamp(-32768.0, 32768.0).to(h.dtype)
        else:
            ctx = ctx_f32.to(h.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        attn_out = self.attn_drop(self.o_proj(ctx)) * row_valid.to(x.dtype)
        x = x + (self.res_scale * attn_out)

        f_in = self.ffn_norm(x)
        gate, up = self.ffn_gate_up(f_in).chunk(2, dim=-1)
        # Bound SwiGLU product smoothly inside FP16 range while preserving linear regime.
        act = F.silu(gate.float()).mul(up.float()).clamp(-32768.0, 32768.0).to(f_in.dtype)
        ffn_out = self.ffn_drop(self.ffn_down(act)) * row_valid.to(x.dtype)
        x = (x + (self.res_scale * ffn_out)) * row_valid.to(x.dtype)
        return x


class UnifiedHSTUTabRanker(nn.Module):
    """Joint `[H<=256; M<=304]` block-causal sequence + heavy-tail tabular ranker."""

    def __init__(self, cfg: UnifiedHSTUTabConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or UnifiedHSTUTabConfig.preset_v100_full()
        c = self.cfg

        self.heavy_tail = HeavyTailPreBasis(n_features=5)

        self.cat_emb = nn.Embedding(c.num_categories, c.cat_emb_dim)
        self.et_emb = nn.Embedding(c.num_event_types, c.event_emb_dim)
        self.esrc_emb = nn.Embedding(c.num_event_sources, c.event_emb_dim)
        self.sid_emb = nn.Embedding(c.num_sid_clusters, c.sid_emb_dim)
        self.hist_pos_emb = nn.Embedding(c.max_hist_len, c.event_emb_dim)
        self.seg_emb = nn.Embedding(2, c.d_model)

        # History token raw dim:
        # hist_emb_unit(128) + user_emb_unit(128) + cos_hu(1) + has_hemb(1) + recency_092(1)
        # + cat_emb + et_emb + esrc_emb + sid_emb + hist_pos_emb
        hist_raw_dim = (
            2 * c.emb_dim
            + 3
            + c.cat_emb_dim
            + 3 * c.event_emb_dim
            + c.sid_emb_dim
        )
        self.hist_in_norm = PureRMSNorm(hist_raw_dim, eps=c.rms_eps)
        self.hist_in_proj = nn.Linear(hist_raw_dim, c.d_model, bias=False)

        # Candidate token raw dim (NO wide(dense) linear shortcut, NO within_cat z-scores):
        # cand_emb_unit(128) + user_emb_unit(128) + cos_cu(1) + has_cemb(1)
        # + retrieval_summary(5: hcos_best, hcos_mean, hcos_et5_10_best, hcat_share, log_M_norm)
        # + HeavyTailPreBasis(31) + causal_tab(2 * causal_tab_dim) + cat_emb + sid_emb
        cand_raw_dim = (
            2 * c.emb_dim
            + 2
            + 5
            + HeavyTailPreBasis.OUT_DIM
            + (2 * c.causal_tab_dim)
            + c.cat_emb_dim
            + c.sid_emb_dim
        )
        self.cand_in_norm = PureRMSNorm(cand_raw_dim, eps=c.rms_eps)
        self.cand_in_proj = nn.Linear(cand_raw_dim, c.d_model, bias=False)

        self.blocks = nn.ModuleList([_HybridAttentionBlock(c, layer_idx=i) for i in range(c.n_layers)])
        self.final_norm = PureRMSNorm(c.d_model, eps=c.rms_eps)
        head_hidden = max(32, c.d_model // 2)
        self.score_mlp = nn.Sequential(
            nn.Linear(c.d_model, head_hidden, bias=True),
            nn.SiLU(),
            PureRMSNorm(head_hidden, eps=c.rms_eps),
        )
        self.score_out = nn.Linear(head_hidden, 1, bias=True)
        # Train-only residual position bias delta (added ONLY in training loss alongside log(PROPENSITY_MH_305);
        # 100% excluded from inference forward so val/test logits carry zero position bias!).
        self.pos_bias_delta = nn.Embedding(305, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.pos_bias_delta.weight)

    @staticmethod
    def _build_block_causal_mask(hist_mask: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        """Build `[B, 1, H+M, H+M]` mask: history->history only; candidate->(history U candidate)."""
        bsz, h_len = hist_mask.shape
        m_len = cand_mask.shape[1]
        total = h_len + m_len
        dev = hist_mask.device

        h_ok = hist_mask.bool()
        c_ok = cand_mask.bool()
        valid_all = torch.cat([h_ok, c_ok], dim=1)  # [B, H+M]

        # Key availability per query block:
        # Queries [0:H] may ONLY attend to keys [0:H] where both q and k are valid history tokens.
        # Queries [H:H+M] may attend to any valid key in [0:H+M] when q is a valid candidate token.
        mask = torch.zeros((bsz, total, total), dtype=torch.bool, device=dev)
        if h_len > 0:
            mask[:, :h_len, :h_len] = h_ok.unsqueeze(2) & h_ok.unsqueeze(1)
        if m_len > 0:
            mask[:, h_len:, :] = c_ok.unsqueeze(2) & valid_all.unsqueeze(1)
        return mask.unsqueeze(1)

    def encode_tokens(
        self,
        *,
        cand_f: torch.Tensor,
        cand_emb: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_mask: torch.Tensor,
        user_emb: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_event_type: torch.Tensor,
        hist_event_source: torch.Tensor,
        hist_mask: torch.Tensor,
        cand_causal_tab: torch.Tensor | None = None,
        cand_sid_id: torch.Tensor | None = None,
        hist_sid_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode strictly separated initial `[B, H, d_model]` and `[B, M, d_model]` token states.

        Also returns normalized candidate unit embeddings `[B, M, 128]` for SoftClone-OvN.
        """
        c = self.cfg
        bsz, m_len, _ = cand_f.shape
        h_len = hist_emb.shape[1]
        if h_len > c.max_hist_len:
            raise ValueError(f"hist_len={h_len} exceeds max_hist_len={c.max_hist_len}")
        if m_len > c.max_cand_len:
            raise ValueError(f"cand_len={m_len} exceeds max_cand_len={c.max_cand_len}")

        dev = cand_f.device
        h_mask_b = hist_mask.bool()
        c_mask_b = cand_mask.bool()

        u_unit = _safe_l2_normalize_fp32(user_emb)                         # [B, 128]
        h_unit = _safe_l2_normalize_fp32(hist_emb, mask=h_mask_b)          # [B, H, 128]
        c_unit = _safe_l2_normalize_fp32(cand_emb, mask=c_mask_b)          # [B, M, 128]

        # ---------------- History tokens [0:H] (ZERO dependency on candidate inputs!) ----------------
        h_cat_idx = hist_cat.long().clamp(0, c.num_categories - 1)
        h_et_idx = hist_event_type.long().clamp(0, c.num_event_types - 1)
        h_es_idx = hist_event_source.long().clamp(0, c.num_event_sources - 1)
        if hist_sid_id is None:
            h_sid_idx = torch.full((bsz, h_len), c.num_sid_clusters - 1, dtype=torch.long, device=dev)
        else:
            h_sid_idx = hist_sid_id.long().clamp(0, c.num_sid_clusters - 1)

        if h_len > 0:
            pos_ids = torch.arange(h_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, h_len)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                u_exp_h = u_unit.unsqueeze(1).expand(bsz, h_len, c.emb_dim)
                cos_hu = (h_unit * u_exp_h).sum(dim=-1, keepdim=True)
                has_hemb = (h_unit.abs().amax(dim=-1, keepdim=True) > 1e-6).float()
                recency = torch.pow(
                    torch.tensor(0.92, device=dev, dtype=torch.float32),
                    pos_ids.float(),
                ).unsqueeze(-1) * h_mask_b.unsqueeze(-1).float()

            h_emb_cat = torch.cat(
                [
                    h_unit.to(self.hist_in_proj.weight.dtype),
                    u_exp_h.to(self.hist_in_proj.weight.dtype),
                    cos_hu.to(self.hist_in_proj.weight.dtype),
                    has_hemb.to(self.hist_in_proj.weight.dtype),
                    recency.to(self.hist_in_proj.weight.dtype),
                    self.cat_emb(h_cat_idx),
                    self.et_emb(h_et_idx),
                    self.esrc_emb(h_es_idx),
                    self.sid_emb(h_sid_idx),
                    self.hist_pos_emb(pos_ids),
                ],
                dim=-1,
            )
            seg_h = self.seg_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
            x_h_in = (self.hist_in_proj(self.hist_in_norm(h_emb_cat)) + seg_h) * h_mask_b.unsqueeze(-1).to(
                self.hist_in_proj.weight.dtype
            )
        else:
            x_h_in = torch.zeros((bsz, 0, c.d_model), dtype=self.hist_in_proj.weight.dtype, device=dev)

        # ---------------- Candidate tokens [H:H+M] ----------------
        c_cat_idx = cand_cat.long().clamp(0, c.num_categories - 1)
        if cand_sid_id is None:
            c_sid_idx = torch.full((bsz, m_len), c.num_sid_clusters - 1, dtype=torch.long, device=dev)
        else:
            c_sid_idx = cand_sid_id.long().clamp(0, c.num_sid_clusters - 1)

        if cand_causal_tab is None:
            cand_causal_tab = torch.zeros((bsz, m_len, c.causal_tab_dim), dtype=torch.float32, device=dev)
        elif cand_causal_tab.shape[-1] != c.causal_tab_dim:
            raise ValueError(f"Expected cand_causal_tab last dim {c.causal_tab_dim}, got {cand_causal_tab.shape[-1]}")

        ht_basis = self.heavy_tail(cand_f, cand_mask=c_mask_b)             # [B, M, 31] FP32
        tab_basis = _compress_causal_tabular_fp32(cand_causal_tab, c_mask_b)  # [B, M, 2*causal_tab_dim] FP32

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_exp_c = u_unit.unsqueeze(1).expand(bsz, m_len, c.emb_dim)
            cos_cu = (c_unit * u_exp_c).sum(dim=-1, keepdim=True)
            has_cemb = (c_unit.abs().amax(dim=-1, keepdim=True) > 1e-6).float()

            if h_len > 0:
                sim_ch = torch.matmul(c_unit, h_unit.transpose(-2, -1))    # [B, M, H]
                valid_pair = c_mask_b.unsqueeze(2) & h_mask_b.unsqueeze(1)
                has_cemb_b = c_mask_b & (c_unit.abs().amax(dim=-1) > 1e-6)
                has_hemb_b = h_mask_b & (h_unit.abs().amax(dim=-1) > 1e-6)
                emb_pair = valid_pair & has_cemb_b.unsqueeze(2) & has_hemb_b.unsqueeze(1)
                has_any_h_emb = emb_pair.any(dim=-1, keepdim=True)
                hcos_best = torch.where(
                    has_any_h_emb,
                    sim_ch.masked_fill(~emb_pair, -float("inf")).amax(dim=-1, keepdim=True),
                    torch.zeros((bsz, m_len, 1), dtype=torch.float32, device=dev),
                )
                hcos_mean = (sim_ch * emb_pair.float()).sum(dim=-1, keepdim=True) / emb_pair.float().sum(
                    dim=-1, keepdim=True
                ).clamp_min(1.0)

                deep_et = h_mask_b & (hist_event_type >= 5) & (hist_event_type <= 10)
                valid_deep_emb = emb_pair & deep_et.unsqueeze(1)
                has_deep_emb = valid_deep_emb.any(dim=-1, keepdim=True)
                hcos_et5_10 = torch.where(
                    has_deep_emb,
                    sim_ch.masked_fill(~valid_deep_emb, -float("inf")).amax(dim=-1, keepdim=True),
                    torch.zeros((bsz, m_len, 1), dtype=torch.float32, device=dev),
                )

                same_hcat = (
                    (c_cat_idx.unsqueeze(2) == h_cat_idx.unsqueeze(1))
                    & valid_pair
                    & (cand_cat.unsqueeze(2) >= 0)
                )
                hcat_share = same_hcat.float().sum(dim=-1, keepdim=True) / h_mask_b.float().sum(
                    dim=1, keepdim=True
                ).unsqueeze(-1).clamp_min(1.0)
            else:
                zeros_bm1 = torch.zeros((bsz, m_len, 1), dtype=torch.float32, device=dev)
                hcos_best = zeros_bm1
                hcos_mean = zeros_bm1
                hcos_et5_10 = zeros_bm1
                hcat_share = zeros_bm1

            log_m_norm = (
                torch.log1p(c_mask_b.float().sum(dim=1, keepdim=True)) / math.log1p(float(c.max_cand_len))
            ).unsqueeze(-1).expand(bsz, m_len, 1) * c_mask_b.unsqueeze(-1).float()
            retrieval_summary = torch.cat([hcos_best, hcos_mean, hcos_et5_10, hcat_share, log_m_norm], dim=-1)

        proj_dtype = self.cand_in_proj.weight.dtype
        c_emb_cat = torch.cat(
            [
                c_unit.to(proj_dtype),
                u_exp_c.to(proj_dtype),
                cos_cu.to(proj_dtype),
                has_cemb.to(proj_dtype),
                retrieval_summary.to(proj_dtype),
                ht_basis.to(proj_dtype),
                tab_basis.to(proj_dtype),
                self.cat_emb(c_cat_idx),
                self.sid_emb(c_sid_idx),
            ],
            dim=-1,
        )
        seg_c = self.seg_emb(torch.ones((1, 1), dtype=torch.long, device=dev))
        x_c_in = (self.cand_in_proj(self.cand_in_norm(c_emb_cat)) + seg_c) * c_mask_b.unsqueeze(-1).to(proj_dtype)
        return x_h_in, x_c_in, c_unit

    def forward_from_tokens(
        self,
        x_h_in: torch.Tensor,
        x_c_in: torch.Tensor,
        hist_mask: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the L hybrid Softmax / SiLU-HSTU blocks and candidate score head.

        Returns ``(scores_fp32 [B, M], x_h_out [B, H, d], x_c_out [B, M, d])``.
        """
        h_len = x_h_in.shape[1]
        h_mask_b = hist_mask.bool()
        c_mask_b = cand_mask.bool()

        attn_mask = self._build_block_causal_mask(h_mask_b, c_mask_b)      # [B, 1, H+M, H+M]
        row_valid = torch.cat([h_mask_b, c_mask_b], dim=1).unsqueeze(-1).float()  # [B, H+M, 1]

        seq = torch.cat([x_h_in, x_c_in], dim=1)
        for blk in self.blocks:
            seq = blk(seq, attn_mask=attn_mask, row_valid=row_valid)

        x_h_out = seq[:, :h_len, :]
        x_c_out = self.final_norm(seq[:, h_len:, :])
        hidden = self.score_mlp(x_c_out)

        with torch.amp.autocast(device_type=seq.device.type, enabled=False):
            scores = F.linear(hidden.float(), self.score_out.weight.float(), self.score_out.bias.float()).squeeze(-1)
            scores = scores * c_mask_b.float()
        return scores, x_h_out, x_c_out

    def forward(
        self,
        *,
        cand_f: torch.Tensor,
        cand_emb: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_mask: torch.Tensor,
        user_emb: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_event_type: torch.Tensor,
        hist_event_source: torch.Tensor,
        hist_mask: torch.Tensor,
        cand_causal_tab: torch.Tensor | None = None,
        cand_sid_id: torch.Tensor | None = None,
        hist_sid_id: torch.Tensor | None = None,
        return_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_h_in, x_c_in, c_unit = self.encode_tokens(
            cand_f=cand_f,
            cand_emb=cand_emb,
            cand_cat=cand_cat,
            cand_mask=cand_mask,
            user_emb=user_emb,
            hist_emb=hist_emb,
            hist_cat=hist_cat,
            hist_event_type=hist_event_type,
            hist_event_source=hist_event_source,
            hist_mask=hist_mask,
            cand_causal_tab=cand_causal_tab,
            cand_sid_id=cand_sid_id,
            hist_sid_id=hist_sid_id,
        )
        scores, x_h_out, x_c_out = self.forward_from_tokens(
            x_h_in=x_h_in,
            x_c_in=x_c_in,
            hist_mask=hist_mask,
            cand_mask=cand_mask,
        )
        if return_states:
            return scores, {
                "x_h_in": x_h_in,
                "x_c_in": x_c_in,
                "x_h_out": x_h_out,
                "x_c_out": x_c_out,
                "cand_embs_unit": c_unit,
            }
        return scores


def per_pos_softclone_ovn_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    cand_cats: torch.Tensor,
    cand_embs_unit: torch.Tensor,
    alpha: float = 0.25,
    cos_thresh: float = 0.93,
    *,
    pos_offset: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strict-FP32 Per-Positive SoftClone-OvN listwise ranking loss.

    For each feed ``b`` having >= 1 valid clicked item ``p`` and >= 1 valid unclicked
    negative ``j``:
        ``l_{b,p} = softplus(logsumexp_{j in N_b}(s_{b,j} + log(w_{b,p,j})) - s_{b,p})``
    where ``w_{b,p,j} = alpha`` if ``(cat_p == cat_j and cat_p >= 0 and cos(e_p, e_j) > cos_thresh)``
    else ``1.0``.

    Feeds with zero clicks, zero negatives, or ``M == 1`` are cleanly skipped without NaN.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    with torch.amp.autocast(device_type=scores.device.type, enabled=False):
        s = scores.float()
        if pos_offset is not None:
            s = s + pos_offset.float()

        valid = cand_mask.bool()
        s = s.masked_fill(~valid, 0.0)
        is_pos = valid & (targets.float() > 0.5)
        is_neg = valid & (targets.float() <= 0.5)

        bsz, m_len = s.shape
        has_pos = is_pos.any(dim=1)
        has_neg = is_neg.any(dim=1)
        active_feed = has_pos & has_neg

        if not bool(active_feed.any()) or m_len <= 1:
            # Preserve valid zero-valued autograd connection to `scores`.
            return s.reshape(-1)[:0].sum()

        if alpha == 1.0:
            log_w = torch.zeros((bsz, m_len, m_len), dtype=torch.float32, device=s.device)
        else:
            e_unit = _safe_l2_normalize_fp32(cand_embs_unit, mask=valid)
            cos_mat = torch.matmul(e_unit, e_unit.transpose(-2, -1))           # [B, M, M]
            cats = cand_cats.long()
            same_cat = (cats.unsqueeze(2) == cats.unsqueeze(1)) & (cats.unsqueeze(2) >= 0)
            is_clone = same_cat & (cos_mat > float(cos_thresh))                # [B, p, j]

            log_alpha = math.log(float(alpha))
            log_w = torch.where(is_clone, log_alpha, 0.0)                      # [B, p, j]

        neg_pair_mask = is_pos.unsqueeze(2) & is_neg.unsqueeze(1)          # [B, p, j]
        # Rows with no active negative pairs receive 0.0 safely so logsumexp never sees all -inf.
        row_active = is_pos & active_feed.unsqueeze(1)                     # [B, p]
        neg_logits = s.unsqueeze(1) + log_w                                # [B, p, j]
        safe_neg_logits = torch.where(neg_pair_mask, neg_logits, torch.full_like(neg_logits, -float("inf")))
        safe_neg_logits = torch.where(row_active.unsqueeze(2), safe_neg_logits, torch.zeros_like(neg_logits))

        lse_neg = torch.logsumexp(safe_neg_logits, dim=-1)                 # [B, p]
        per_pos_loss = F.softplus(lse_neg - s) * row_active.float()        # [B, p]

        if pos_weights is not None:
            return _weighted_per_feed_loss(per_pos_loss, pos_weights, row_active)
        pos_cnt = is_pos.float().sum(dim=1).clamp_min(1.0)
        per_feed_loss = (per_pos_loss.sum(dim=1) / pos_cnt) * active_feed.float()
        return per_feed_loss.sum() / active_feed.float().sum().clamp_min(1.0)


def _weighted_per_feed_loss(
    per_pos_loss: torch.Tensor, pos_weights: torch.Tensor, active_pos: torch.Tensor,
) -> torch.Tensor:
    weights = pos_weights.to(torch.float64).masked_fill(~active_pos, 0.0).clamp_min(0.0)
    pos_count = active_pos.sum(dim=1).clamp_min(1)
    feed_weights = weights.sum(dim=1) / pos_count
    # The within-feed weight sum cancels against its factor in the mean
    # positive weight, leaving this weighted numerator over the click count.
    weighted_feed_losses = (per_pos_loss * weights).sum(dim=1) / pos_count
    total_weight = feed_weights.sum()
    numerator = weighted_feed_losses.sum()
    if not bool(torch.isfinite(total_weight) & torch.isfinite(numerator)):
        raise ValueError("Nonfinite weighted loss numerator or feed-weight sum")
    return (numerator / torch.where(total_weight > 0.0, total_weight, 1.0)).to(per_pos_loss.dtype)


class DenseOnlyEMA:
    """Exponential moving average over dense parameters ONLY (skips nn.Embedding / nn.EmbeddingBag)."""

    def __init__(self, model: nn.Module, decay: float = 0.9995) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates: int = 0
        self.shadow = {name: param.detach().float().clone() for name, param in self._tracked_parameters(model)}
        self.skipped_names = tuple(name for name, _ in model.named_parameters() if name not in self.shadow)

    @staticmethod
    def _tracked_parameters(model: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
        embedding_ids = {
            id(p)
            for m in model.modules()
            if isinstance(m, (nn.Embedding, nn.EmbeddingBag))
            for p in m.parameters(recurse=False)
        }
        for name, param in model.named_parameters():
            if param.requires_grad and param.is_floating_point() and id(param) not in embedding_ids:
                yield name, param

    @torch.no_grad()
    def reset(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].copy_(param.detach())
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=one_minus_d)
        self.num_updates += 1

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA dense weights into ``model`` and restore exact live weights on exit."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "skipped_names": list(self.skipped_names),
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any], *, preserve_decay: bool = True) -> None:
        if not preserve_decay:
            self.decay = float(state["decay"])
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow: Mapping[str, torch.Tensor] = state["shadow"]
        for name in list(self.shadow.keys()):
            if name not in loaded_shadow:
                raise KeyError(f"DenseOnlyEMA missing parameter {name!r} in checkpoint")
            self.shadow[name] = loaded_shadow[name].detach().float().to(self.shadow[name].device).clone()


_MANIFEST_MODEL_FLAGS = ("use_within_cat_pctrank", "use_clone_cluster", "use_shortterm_richness", "zero_corpus_control")


class ChunkedCheckpointManager:
    """Publish immutable checkpoint generations with an atomic selector."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        *,
        max_chunk_minutes: float = 195.0,
        max_ckpt_mb: float = 450.0,
        clock_fn: Callable[[], float] = time.monotonic,
        start_monotonic: float | None = None,
    ) -> None:
        if max_chunk_minutes <= 0.0:
            raise ValueError(f"max_chunk_minutes must be > 0, got {max_chunk_minutes}")
        if max_ckpt_mb <= 0.0:
            raise ValueError(f"max_ckpt_mb must be > 0, got {max_ckpt_mb}")
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.max_chunk_minutes = float(max_chunk_minutes)
        self.max_ckpt_mb = float(max_ckpt_mb)
        self._clock_fn = clock_fn
        self._t0 = float(start_monotonic) if start_monotonic is not None else float(self._clock_fn())

    def elapsed_minutes(self) -> float:
        return (float(self._clock_fn()) - self._t0) / 60.0

    def remaining_minutes(self) -> float:
        return max(0.0, self.max_chunk_minutes - self.elapsed_minutes())

    def should_stop_for_chunk_budget(self) -> bool:
        return self.elapsed_minutes() >= self.max_chunk_minutes

    @staticmethod
    def _pointer(directory: Path, tag: str) -> Path:
        if re.fullmatch(r"[A-Za-z0-9_-]+", tag) is None:
            raise ValueError(f"Invalid checkpoint tag {tag!r}")
        return directory / ("CURRENT" if tag == "latest" else f"CURRENT.{tag}")

    @classmethod
    def current_path(cls, directory: Path, tag: str = "latest") -> Path:
        pointer = cls._pointer(directory, tag)
        try:
            generation = pointer.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return directory / f"ckpt_{tag}.pt"
        if re.fullmatch(r"[0-9a-f]{32}", generation) is None:
            raise ValueError(f"Invalid checkpoint generation in {pointer}")
        model = directory / "gens" / generation / "model.pt"
        if not model.is_file():
            raise FileNotFoundError(f"Checkpoint selected by {pointer} is missing: {model}")
        return model

    @staticmethod
    def manifest_path(model: Path) -> Path:
        generation_manifest = model.with_name("manifest.json")
        if model.name == "model.pt" and (model.parent.parent.name == "gens" or generation_manifest.is_file()):
            return generation_manifest
        return model.with_name("checkpoint_manifest.json")

    def save_atomic(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scaler: Any | None = None,
        scheduler: Any | None = None,
        ema: DenseOnlyEMA | None = None,
        step: int = 0,
        epoch: int = 0,
        feed_cursor: int = 0,
        status: str = "PARTIAL_RESUME",
        tag: str = "latest",
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Commit the training and RNG state after both generation files are durable."""
        pointer = self._pointer(self.ckpt_dir, tag)
        gens = self.ckpt_dir / "gens"
        gens.mkdir(parents=True, exist_ok=True)
        _sync_directory(self.ckpt_dir)
        generation = gens / uuid4().hex

        cfg = getattr(model, "cfg", None)
        model_config = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else None
        payload: dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "feed_cursor": int(feed_cursor),
            "status": str(status),
            "elapsed_minutes": float(self.elapsed_minutes()),
            "config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "py_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "extra": extra or {},
        }

        with TemporaryDirectory(dir=gens, prefix=".staging-") as temp:
            workspace = Path(temp)
            staging = workspace / generation.name
            staging.mkdir()
            model_path = staging / "model.pt"
            with model_path.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            del payload
            size_mb = round(model_path.stat().st_size / (1024.0 * 1024.0), 3)
            if size_mb >= self.max_ckpt_mb:
                raise RuntimeError(
                    f"Checkpoint size {size_mb:.2f} MB >= max_ckpt_mb={self.max_ckpt_mb:.1f} MB "
                    f"(exceeds ci_bridge 500 MB upload guard)"
                )
            with model_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest = {
                "tag": tag,
                "file": model_path.name,
                "size_mb": size_mb,
                "max_ckpt_mb": self.max_ckpt_mb,
                "sha256": digest,
                "status": status,
                "step": int(step),
                "epoch": int(epoch),
                "feed_cursor": int(feed_cursor),
                "elapsed_minutes": round(self.elapsed_minutes(), 4),
                "max_chunk_minutes": self.max_chunk_minutes,
            }
            for key in ("quantiles_fitted", "diagnostic", "has_kd_ancestry"):
                if extra is not None and key in extra:
                    manifest[key] = extra[key]
            if model_config is not None:
                for key in _MANIFEST_MODEL_FLAGS:
                    if key in model_config:
                        manifest[key] = model_config[key]
            with (staging / "manifest.json").open("wb") as stream:
                stream.write((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(staging)
            staging.rename(generation)
            _sync_directory(gens)
            staged_pointer = workspace / pointer.name
            with staged_pointer.open("wb") as stream:
                stream.write((generation.name + "\n").encode("ascii"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged_pointer, pointer)
            _sync_directory(self.ckpt_dir)
        return generation / "model.pt"

    @staticmethod
    def read_verified_checkpoint(path: Path, *, require_nokd_parent: bool = False) -> tuple[dict[str, Any], str]:
        """Hash and deserialize the same open checkpoint before trusting its state."""
        payload, digest, _ = ChunkedCheckpointManager._read_verified_checkpoint(
            path, require_nokd_parent=require_nokd_parent,
        )
        return payload, digest

    @staticmethod
    def _read_verified_checkpoint(
        path: Path, *, require_nokd_parent: bool,
    ) -> tuple[dict[str, Any], str, bool | None]:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        manifest_path = ChunkedCheckpointManager.manifest_path(path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Checkpoint manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_bytes())
        if not isinstance(manifest, dict) or manifest.get("file") != path.name:
            raise ValueError(f"Checkpoint manifest does not identify {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if manifest.get("sha256") != digest:
                raise ValueError(f"Checkpoint manifest SHA-256 mismatch: {path}")
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or not isinstance(payload.get("extra", {}), dict):
            raise ValueError(f"Invalid checkpoint payload or metadata: {path}")
        for key in ("step", "epoch", "feed_cursor", "status"):
            if manifest.get(key) != payload.get(key):
                raise ValueError(f"Checkpoint manifest {key} mismatch: {path}")
        for key in ("quantiles_fitted", "diagnostic"):
            if key in manifest and (type(manifest[key]) is not bool or manifest[key] is not payload.get("extra", {}).get(key)):
                raise ValueError(f"Checkpoint manifest {key} mismatch: {path}")
        config = payload.get("config") or {}
        for key in _MANIFEST_MODEL_FLAGS:
            if key in config or key in manifest:
                saved_flag = manifest.get(key)
                if type(saved_flag) is not bool or saved_flag is not config.get(key):
                    raise ValueError(f"Checkpoint manifest {key} mismatch: {path}")
        has_kd_ancestry = ChunkedCheckpointManager._checkpoint_has_kd_ancestry(
            payload, manifest, require_nokd_parent=require_nokd_parent,
        )
        return payload, digest, has_kd_ancestry

    @staticmethod
    def _checkpoint_has_kd_ancestry(
        payload: dict[str, Any], manifest: dict[str, Any], *, require_nokd_parent: bool,
    ) -> bool | None:
        records = [payload, manifest]
        seen: set[int] = set()
        kd_reason = None
        unknown_reason = None
        has_nokd_evidence = False
        has_explicit_nokd = False
        has_init_from = False
        ancestry_reason = "requires has_kd_ancestry=False when recorded"
        weight_reason = "requires explicit teacher_weight=0.0 in checkpoint provenance"
        teacher_sources = (
            "teacher_mode", "teacher_sha256", "teacher_manifest", "teacher_manifest_sha256", "teacher_source",
            "teacher_source_sha256", "teacher_flat", "teacher_parquet_dir", "teacher_feeds", "teacher_items",
        )
        teacher_sources += tuple(f"source_{key}" for key in teacher_sources)
        while records:
            record = records.pop()
            if id(record) in seen:
                continue
            seen.add(id(record))
            if not isinstance(record, Mapping):
                unknown_reason = unknown_reason or "found invalid checkpoint provenance"
                continue
            for key in ("extra", "metadata", "config", "feature_provenance", "resume_inputs"):
                if record.get(key) is not None:
                    records.append(record[key])
            init_ref = record.get("init_from")
            if init_ref is not None and init_ref != "":
                has_init_from = True
                if isinstance(init_ref, Mapping):
                    records.append(init_ref)
            if "has_kd_ancestry" in record:
                ancestry = record["has_kd_ancestry"]
                if ancestry is True:
                    kd_reason = kd_reason or ancestry_reason
                elif ancestry is False:
                    has_nokd_evidence = True
                    has_explicit_nokd = True
                else:
                    unknown_reason = unknown_reason or ancestry_reason
            for key in ("teacher_weight", "source_teacher_weight"):
                if key not in record:
                    continue
                weight = record[key]
                if type(weight) not in (float, int):
                    unknown_reason = unknown_reason or weight_reason
                elif weight > 0.0:
                    kd_reason = kd_reason or weight_reason
                elif weight != 0.0:
                    unknown_reason = unknown_reason or weight_reason
                elif key == "teacher_weight":
                    has_nokd_evidence = True
            for key in teacher_sources:
                source = record.get(key)
                if source is None or (isinstance(source, str) and source == "none" and key.endswith("teacher_mode")):
                    continue
                if isinstance(source, (str, bytes, Path, Mapping, list, tuple)):
                    if source:
                        kd_reason = kd_reason or "forbids a teacher manifest or source"
                else:
                    unknown_reason = unknown_reason or "found invalid teacher source provenance"

        if kd_reason is not None:
            ancestry = True
        elif unknown_reason is None and (has_explicit_nokd or (has_nokd_evidence and not has_init_from)):
            ancestry = False
        else:
            ancestry = None
        if require_nokd_parent and ancestry is not False:
            raise ValueError(f"--require-nokd-parent {kd_reason or unknown_reason or weight_reason}")
        return ancestry

    def load_atomic(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scaler: Any | None = None,
        scheduler: Any | None = None,
        ema: DenseOnlyEMA | None = None,
        tag: str = "latest",
        restore_rng: bool = True,
        require_nokd_parent: bool = False,
        validate_extra: Callable[[dict[str, Any]], None] | None = None,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Restore exact training, optimizer, EMA, and RNG state from an atomic checkpoint.

        Always deserializes onto CPU (`map_location="cpu"`) to avoid 2x CUDA VRAM spikes and
        guarantee PyTorch 2.5.1 `CUDAGeneratorImpl::set_state` receives strictly CPU `uint8` tensors.
        """
        _ = map_location  # Retained for signature backward-compatibility; load strictly via CPU.
        payload, _, has_kd_ancestry = self._read_verified_checkpoint(
            self.current_path(self.ckpt_dir, tag), require_nokd_parent=require_nokd_parent,
        )
        if validate_extra is not None:
            validate_extra(payload.get("extra", {}))
        cfg = getattr(model, "cfg", None)
        if hasattr(cfg, "__dataclass_fields__"):
            current_config = asdict(cfg)
            saved_config = dict(payload.get("config") or {})
            if "zero_corpus_control" in current_config:
                saved_config.setdefault("zero_corpus_control", False)
            if saved_config != current_config:
                raise ValueError("Checkpoint model config mismatch on reload")
        ema_state = payload.get("ema_state_dict")
        if ema is not None and ema_state is None:
            raise ValueError("Checkpoint is missing ema_state_dict required for --resume")
        enabled_scaler = scaler if scaler is not None and scaler.is_enabled() else None
        components = (
            ("optimizer_state_dict", optimizer),
            ("scheduler_state_dict", scheduler),
            ("scaler_state_dict", enabled_scaler),
        )
        for key, component in components:
            if component is not None and (not isinstance(payload.get(key), dict)
                                          or (key == "scaler_state_dict" and not payload[key])):
                raise ValueError(f"Checkpoint is missing or has invalid {key} required for --resume")
        if scheduler is not None:
            scheduler_state = payload["scheduler_state_dict"]
            last_epoch = scheduler_state.get("last_epoch")
            if type(last_epoch) is not int or (int(payload["step"]) > 0 and last_epoch < 0):
                raise ValueError("Checkpoint has invalid scheduler_state_dict required for --resume: "
                                 "expected integer last_epoch >= 0 after step 0")
            base_lrs = scheduler_state.get("base_lrs")
            try:
                valid_base_lrs = (
                    isinstance(base_lrs, list)
                    and bool(base_lrs)
                    and (optimizer is None or len(base_lrs) == len(optimizer.param_groups))
                    and all(isinstance(lr, (int, float)) and not isinstance(lr, bool)
                            and math.isfinite(float(lr)) and float(lr) >= 0.0 for lr in base_lrs)
                )
            except OverflowError:
                valid_base_lrs = False
            if not valid_base_lrs:
                raise ValueError("Checkpoint has invalid scheduler_state_dict required for --resume: "
                                 "expected non-empty base_lrs with finite nonnegative numbers "
                                 "and one entry per optimizer parameter group")
        if restore_rng:
            for key in ("py_rng_state", "np_rng_state", "torch_rng_state"):
                if payload.get(key) is None:
                    raise ValueError(f"Checkpoint is missing {key} required for --resume")
            if not isinstance(payload["torch_rng_state"], torch.Tensor):
                raise ValueError("Checkpoint has invalid torch_rng_state required for --resume")
            cuda_device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if cuda_device_count > 0:
                cuda_states = payload.get("cuda_rng_state")
                if (not isinstance(cuda_states, (list, tuple)) or len(cuda_states) != cuda_device_count
                        or any(state is None for state in cuda_states)):
                    raise ValueError("Checkpoint is missing or has invalid cuda_rng_state required for --resume: "
                                     f"expected one RNG state per CUDA device ({cuda_device_count})")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        for key, component in components:
            if component is not None:
                state = dict(payload[key]) if key == "scheduler_state_dict" else payload[key]
                component.load_state_dict(state)
        if ema is not None:
            ema.load_state_dict(ema_state, preserve_decay=False)

        if restore_rng:
            restore_rng_states(payload)

        return {
            "step": int(payload["step"]),
            "epoch": int(payload["epoch"]),
            "feed_cursor": int(payload["feed_cursor"]),
            "status": str(payload.get("status", "UNKNOWN")),
            "elapsed_minutes": float(payload.get("elapsed_minutes", 0.0)),
            "has_kd_ancestry": has_kd_ancestry,
            "extra": payload.get("extra", {}),
        }

    @staticmethod
    def load_weights_only(
        ckpt_path: str | Path,
        *,
        model: nn.Module,
        ema: DenseOnlyEMA | None = None,
        validate_extra: Callable[[dict[str, Any]], None] | None = None,
        raw_live: bool = False,
        require_nokd_parent: bool = False,
    ) -> dict[str, Any]:
        """Warm-start from exported weights and seed the current run's EMA."""
        pt = Path(ckpt_path)
        if pt.is_dir():
            pt = ChunkedCheckpointManager.current_path(pt)
        if not pt.is_file():
            raise FileNotFoundError(f"--init-from checkpoint not found: {pt}")

        payload, digest, has_kd_ancestry = ChunkedCheckpointManager._read_verified_checkpoint(
            pt, require_nokd_parent=require_nokd_parent,
        )
        source_extra = payload.get("extra", {})
        if validate_extra is not None:
            validate_extra(source_extra)
        extra = {
            "source_sha256": digest,
            "source_lineage": source_extra.get("training_lineage"),
            "source_diagnostic": source_extra.get("diagnostic") is True,
            "has_kd_ancestry": has_kd_ancestry,
        }
        if require_nokd_parent:
            extra["source_teacher_weight"] = 0.0
        source_state = payload.get("model_state_dict", payload)
        target_state = model.state_dict()
        optional_keys = getattr(model, "weights_only_optional_keys", None)
        optional = optional_keys() if optional_keys is not None else ()
        missing = target_state.keys() - source_state.keys()
        required_missing = sorted(missing.difference(optional))
        if required_missing:
            raise ValueError(f"Missing keys in --init-from checkpoint: {', '.join(required_missing)}")

        ema_state = payload.get("ema_state_dict")
        use_exported = ema_state is not None and not raw_live
        state = copy(source_state) if missing or use_exported else source_state
        if missing:
            state.update((name, target_state[name]) for name in missing)
        if use_exported:
            shadow = ema_state["shadow"]
            tracked_names = ema.shadow.keys() if ema is not None else {
                name for name, _ in DenseOnlyEMA._tracked_parameters(model)
            }
            source_shadow_keys = source_state.keys() & tracked_names
            differences = sorted(shadow.keys() ^ source_shadow_keys)
            if differences:
                raise ValueError(f"EMA checkpoint keys mismatch: {', '.join(differences)}")
            for name, value in shadow.items():
                if value.shape != source_state[name].shape:
                    raise ValueError(f"EMA checkpoint size mismatch for {name}")
            state.update(shadow)
        model.load_state_dict(state, strict=True)
        if ema is not None:
            ema.reset(model)
        extra["source_weight_mode"] = "exported_ema" if use_exported else "raw_live"

        return {
            "init_from": str(pt),
            **extra,
            "source_step": int(payload.get("step", 0)) if isinstance(payload, dict) else 0,
            "source_epoch": int(payload.get("epoch", 0)) if isinstance(payload, dict) else 0,
        }


def snapshot_rng_states() -> dict[str, Any]:
    """Capture a tiny CPU snapshot (~8 KB) of Python, NumPy, Torch, and CUDA RNG states."""
    cuda_rng: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_rng = [s.detach().cpu().to(torch.uint8).clone() for s in torch.cuda.get_rng_state_all()]
    return {
        "py_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state().detach().cpu().to(torch.uint8).clone(),
        "cuda_rng_state": cuda_rng,
    }


def restore_rng_states(rng_snapshot: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, Torch, and CUDA RNG states safely (casting CUDA states to CPU `uint8`)."""
    if rng_snapshot.get("py_rng_state") is not None:
        random.setstate(rng_snapshot["py_rng_state"])
    if rng_snapshot.get("np_rng_state") is not None:
        np.random.set_state(rng_snapshot["np_rng_state"])
    if rng_snapshot.get("torch_rng_state") is not None:
        rng_cpu = rng_snapshot["torch_rng_state"]
        if isinstance(rng_cpu, torch.Tensor):
            torch.set_rng_state(rng_cpu.detach().cpu().to(torch.uint8))
    cuda_states = rng_snapshot.get("cuda_rng_state")
    if (
        torch.cuda.is_available()
        and isinstance(cuda_states, (list, tuple))
        and cuda_states
        and len(cuda_states) == torch.cuda.device_count()
    ):
        cpu_cuda_states = [
            s.detach().cpu().to(torch.uint8)
            if isinstance(s, torch.Tensor)
            else torch.as_tensor(s, dtype=torch.uint8, device="cpu")
            for s in cuda_states
        ]
        torch.cuda.set_rng_state_all(cpu_cuda_states)


def validate_embedding_memmap(memmap_path: str | Path | None) -> dict[str, Any]:
    """Strict fail-fast validation of `item_embeddings/data.memmap` AND `data.meta` (`Sol P0-5`)."""
    if memmap_path is None:
        raise FileNotFoundError(
            "Missing `item_embeddings/data.memmap` (pass `--allow-missing-memmap` ONLY in synthetic unit tests)"
        )
    p = Path(memmap_path)
    if not p.is_file():
        raise FileNotFoundError(f"Embedding memmap file not found: {p}")

    size_bytes = p.stat().st_size
    if size_bytes <= 0 or (size_bytes % 128) != 0:
        raise ValueError(f"Invalid `data.memmap` byte size {size_bytes} at {p} (must be > 0 and divisible by 128)")
    n_rows = size_bytes // 128

    meta_path = p.with_name("data.meta")
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing required `data.meta` next to {p} (pass `--allow-missing-memmap` ONLY in synthetic unit tests)"
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {meta_path}: {exc}") from exc

    if not isinstance(meta, dict) or not meta:
        raise ValueError(f"Empty or non-object `data.meta` at {meta_path}")
    if "dtype" not in meta or str(meta["dtype"]).strip().lower() not in ("int8", "|i1", "i1"):
        raise ValueError(f"Invalid or missing `dtype` in {meta_path}: {meta.get('dtype')!r} (expected 'int8')")

    shape = meta.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or isinstance(shape[0], bool)
        or isinstance(shape[1], bool)
        or not isinstance(shape[0], int)
        or not isinstance(shape[1], int)
    ):
        raise ValueError(f"Invalid or missing `shape` in {meta_path}: {shape!r} (expected [N, 128] integers)")

    meta_rows, meta_dim = int(shape[0]), int(shape[1])
    if meta_rows <= 0 or meta_dim != 128:
        raise ValueError(f"Invalid `shape` dimensions in {meta_path}: {shape!r} (expected N > 0 and dim == 128)")

    if "order" in meta and meta["order"] is not None and meta["order"] != "C":
        raise ValueError(f"Unsupported array order in {meta_path}: {meta.get('order')!r} (strictly requires 'C')")

    if size_bytes != meta_rows * 128:
        raise ValueError(
            f"Byte size mismatch between {meta_path} (shape={shape} -> {meta_rows * 128} bytes) "
            f"and {p} ({size_bytes} bytes)"
        )

    with p.open("rb", buffering=0) as fh:
        first_row = fh.read(128)
        fh.seek((n_rows - 1) * 128)
        last_row = fh.read(128)
    if len(first_row) != 128 or len(last_row) != 128:
        raise ValueError(f"Truncated read on first/last 128-byte embedding row in {p}")

    return {"path": str(p), "n_rows": int(n_rows), "size_bytes": int(size_bytes), "order": meta.get("order", "C")}


class ShardEmbeddingBank:
    """Compact in-RAM `int8 [U, 128]` embedding bank for one shard's unique valid `ridx`s.

    Eliminates all per-batch disk I/O (~30-45 MB RAM per 6,132-feed shard, zero `np.memmap` WorkingSet bloat).
    """

    def __init__(self, uniq_ids: np.ndarray, int8_embs: np.ndarray, total_rows: int) -> None:
        self.uniq_ids = np.asarray(uniq_ids, dtype=np.int64)
        self.int8_embs = np.asarray(int8_embs, dtype=np.int8)
        self.total_rows = int(total_rows)

    def gather_fp32(self, indices: np.ndarray) -> np.ndarray:
        out = np.zeros((*indices.shape, 128), dtype=np.float32)
        if self.uniq_ids.size == 0 or indices.size == 0:
            return out
        flat_idx = indices.reshape(-1)
        ok = (flat_idx >= 0) & (flat_idx < self.total_rows)
        if not np.any(ok):
            return out
        q = flat_idx[ok]
        pos = np.searchsorted(self.uniq_ids, q)
        pos_clamped = np.minimum(pos, self.uniq_ids.size - 1)
        hit = self.uniq_ids[pos_clamped] == q
        if np.any(hit):
            ok_positions = np.flatnonzero(ok)[hit]
            out.reshape(-1, 128)[ok_positions] = self.int8_embs[pos_clamped[hit]].astype(np.float32) / 127.0
        return out


class PersistentInt8EmbeddingStore:
    """Persistent unbuffered file handle + sorted coalesced-span `readinto` reader for `data.memmap`.

    Avoids both Python per-feed `open()+seek()` stalls AND Windows `np.memmap` `MapViewOfFile`
    multi-GiB WorkingSet bloat on 31.6 GiB hosts.
    """

    def __init__(
        self,
        memmap_path: str | Path,
        *,
        coalesce_gap_rows: int = 1024,
        max_span_rows: int = 32768,
    ) -> None:
        self.path = Path(memmap_path)
        self.total_rows = self.path.stat().st_size // 128
        self.coalesce_gap_rows = max(0, int(coalesce_gap_rows))
        self.max_span_rows = max(64, int(max_span_rows))
        self._fh = self.path.open("rb", buffering=0)
        self._scratch = bytearray(self.max_span_rows * 128)
        self._scratch_mv = memoryview(self._scratch)
        self._scratch_i8 = np.frombuffer(self._scratch, dtype=np.int8).reshape(self.max_span_rows, 128)

    def close(self) -> None:
        if getattr(self, "_fh", None) is not None and not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> PersistentInt8EmbeddingStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def gather_unique_int8(self, uniq_sorted_ids: np.ndarray) -> np.ndarray:
        """Read `int8 [U, 128]` for strictly ascending valid `[0, total_rows)` row indices."""
        u_len = int(uniq_sorted_ids.shape[0])
        out = np.zeros((u_len, 128), dtype=np.int8)
        if u_len == 0:
            return out

        out_u8_mv = memoryview(out.view(np.uint8).reshape(-1))
        if u_len == 1:
            r0 = int(uniq_sorted_ids[0])
            self._fh.seek(r0 * 128)
            self._fh.readinto(out_u8_mv[:128])
            return out

        diffs = uniq_sorted_ids[1:] - uniq_sorted_ids[:-1]
        breaks = np.flatnonzero(diffs > self.coalesce_gap_rows) + 1
        starts = np.empty(breaks.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = breaks
        ends = np.empty_like(starts)
        ends[:-1] = breaks
        ends[-1] = u_len

        fh = self._fh
        scratch_mv = self._scratch_mv
        scratch_i8 = self._scratch_i8
        max_span = self.max_span_rows

        for s, e in zip(starts.tolist(), ends.tolist()):
            if e - s == 1:
                r0 = int(uniq_sorted_ids[s])
                fh.seek(r0 * 128)
                fh.readinto(out_u8_mv[s * 128 : (s + 1) * 128])
                continue
            cur = s
            while cur < e:
                r_start = int(uniq_sorted_ids[cur])
                sub_end = e
                if int(uniq_sorted_ids[e - 1]) - r_start >= max_span:
                    sub_end = int(np.searchsorted(uniq_sorted_ids[cur:e], r_start + max_span, side="left")) + cur
                n_span = int(uniq_sorted_ids[sub_end - 1]) - r_start + 1
                fh.seek(r_start * 128)
                fh.readinto(scratch_mv[: n_span * 128])
                rel = uniq_sorted_ids[cur:sub_end] - r_start
                out[cur:sub_end] = scratch_i8[rel]
                cur = sub_end
        return out

    def gather_fp32(self, indices: np.ndarray) -> np.ndarray:
        """Gather arbitrary shape `indices -> [*indices.shape, 128]` float32 (/127.0) in one sorted pass."""
        out = np.zeros((*indices.shape, 128), dtype=np.float32)
        if indices.size == 0 or self.total_rows <= 0:
            return out
        flat_idx = indices.reshape(-1).astype(np.int64, copy=False)
        ok = (flat_idx >= 0) & (flat_idx < self.total_rows)
        if not np.any(ok):
            return out
        uniq, inv = np.unique(flat_idx[ok], return_inverse=True)
        embs_f32 = self.gather_unique_int8(uniq).astype(np.float32) / 127.0
        out.reshape(-1, 128)[ok] = embs_f32[inv]
        return out

    def prefetch_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        max_hist_len: int = 256,
        max_cand_len: int = 304,
    ) -> ShardEmbeddingBank:
        """Prefetch all unique item embeddings referenced by a shard's feed rows in ONE monotonic sweep."""
        parts: list[np.ndarray] = []
        for r in rows:
            c_eidx = r.get("item_id__embedding_idx")
            if c_eidx:
                parts.append(np.asarray(c_eidx[:max_cand_len], dtype=np.int64))
            h_eidx = r.get("history__item_id__embedding_idx")
            if h_eidx:
                parts.append(np.asarray(h_eidx[:max_hist_len], dtype=np.int64))
        if not parts or self.total_rows <= 0:
            return ShardEmbeddingBank(np.zeros(0, dtype=np.int64), np.zeros((0, 128), dtype=np.int8), self.total_rows)
        all_ids = np.concatenate(parts, axis=0)
        valid_ids = all_ids[(all_ids >= 0) & (all_ids < self.total_rows)]
        if valid_ids.size == 0:
            return ShardEmbeddingBank(np.zeros(0, dtype=np.int64), np.zeros((0, 128), dtype=np.int8), self.total_rows)
        uniq = np.unique(valid_ids)
        embs_i8 = self.gather_unique_int8(uniq)
        return ShardEmbeddingBank(uniq, embs_i8, self.total_rows)


def _gather_int8_embeddings(
    emb_source: np.ndarray | str | Path | PersistentInt8EmbeddingStore | ShardEmbeddingBank,
    indices: np.ndarray,
    n_total_rows: int | None = None,
) -> np.ndarray:
    """Gather `[*indices.shape, 128]` float32 (/127.0) vectors from Bank, Store, ndarray, or `.memmap` path."""
    if isinstance(emb_source, (ShardEmbeddingBank, PersistentInt8EmbeddingStore)):
        return emb_source.gather_fp32(indices)

    if isinstance(emb_source, (str, Path)):
        with PersistentInt8EmbeddingStore(emb_source) as store:
            if n_total_rows is not None:
                store.total_rows = int(n_total_rows)
            return store.gather_fp32(indices)

    total = emb_source.shape[0]
    out = np.zeros((*indices.shape, 128), dtype=np.float32)
    flat_idx = indices.reshape(-1)
    ok = (flat_idx >= 0) & (flat_idx < total)
    if np.any(ok):
        out.reshape(-1, 128)[ok] = emb_source[flat_idx[ok]].astype(np.float32) / 127.0
    return out


def collate_raw_avito_parquet_rows(
    rows: list[Mapping[str, Any]],
    *,
    emb_memmap: np.ndarray | str | Path | PersistentInt8EmbeddingStore | ShardEmbeddingBank | None = None,
    max_hist_len: int = 256,
    max_cand_len: int = 304,
    device: str | torch.device = "cpu",
    corpus_history: Any = None,
    corpus_split: str = "train",
    allow_missing_timestamps: bool = False,
    validate_cold_indicators: bool = False,
) -> dict[str, torch.Tensor]:
    """Collate raw `competition/{train,val,test}/impressions/part-*.parquet` feed rows into padded tensors."""
    bsz = len(rows)
    if bsz == 0:
        raise ValueError("collate_raw_avito_parquet_rows received empty rows list")

    m_lens = [min(len(r["item_id"]), max_cand_len) for r in rows]
    h_lens = [min(len(r["history__item_id"] or []), max_hist_len) for r in rows]
    m_pad = max(1, max(m_lens))
    h_pad = max(1, max(h_lens))

    cand_f = np.full((bsz, m_pad, 5), np.nan, dtype=np.float32)
    cand_cat = np.full((bsz, m_pad), 55, dtype=np.int64)
    cand_item_id = np.zeros((bsz, m_pad), dtype=np.int64)
    cand_pos = np.full((bsz, m_pad), -1, dtype=np.int32)
    cand_eidx = np.full((bsz, m_pad), -1, dtype=np.int64)
    cand_mask = np.zeros((bsz, m_pad), dtype=bool)
    targets = np.zeros((bsz, m_pad), dtype=np.float32)
    feed_ids = _as_1d_int64([row["feed_id"] for row in rows], "feed_id")
    user_ids = np.zeros(bsz, dtype=np.int32)
    user_emb = np.zeros((bsz, 128), dtype=np.float32)

    hist_item_id = np.full((bsz, h_pad), -1, dtype=np.int64)
    hist_cat = np.full((bsz, h_pad), 55, dtype=np.int64)
    hist_et = np.full((bsz, h_pad), 11, dtype=np.int64)
    hist_esrc = np.full((bsz, h_pad), 32, dtype=np.int64)
    hist_eidx = np.full((bsz, h_pad), -1, dtype=np.int64)
    hist_mask = np.zeros((bsz, h_pad), dtype=bool)

    causal_tab_present = np.asarray([row.get("cand_causal_tab") is not None for row in rows])
    cand_causal_tab = np.zeros((bsz, m_pad, 3), dtype=np.float32) if causal_tab_present.any() else None

    if corpus_history is not None:
        user_ids[:] = corpus_history.checked_user_ids([row["user_id"] for row in rows])
        raw_cand_cat = np.zeros_like(cand_cat)
        raw_cand_item = np.zeros_like(cand_item_id)
    else:
        raw_cand_cat = raw_cand_item = None
    for b, row in enumerate(rows):
        if corpus_history is None:
            user_ids[b] = int(row["user_id"])
        u_arr = np.asarray(row["user_embedding"], dtype=np.float32)
        if u_arr.size == 128:
            user_emb[b] = u_arr * (1.0 / 127.0)

        m = m_lens[b]
        if m > 0:
            cand_mask[b, :m] = True
            items = np.asarray(row["item_id"][:m])
            if raw_cand_item is not None:
                raw_cand_item[b, :m] = corpus_history.checked_candidate_ids(items, "item_id")
            if items.dtype.kind == "u" and (items > np.iinfo(np.int64).max).any():
                raise ValueError("Candidate item_id exceeds the model's signed int64 range")
            cand_item_id[b, :m] = items
            if "pos" in row and row["pos"] is not None:
                cand_pos[b, :m] = np.asarray(row["pos"][:m], dtype=np.int32)
            for k, col in enumerate(("f1", "f2", "f3", "f4", "f5")):
                cand_f[b, :m, k] = np.asarray(row[col][:m], dtype=np.float32)
            cats = row["category_id"][:m]
            if corpus_history is not None:
                cats = corpus_history.checked_candidate_ids(cats, "cat_id")
            else:
                cats = np.asarray(cats, dtype=np.int64)
            if raw_cand_cat is not None:
                raw_cand_cat[b, :m] = cats
            cand_cat[b, :m] = np.where((cats >= 0) & (cats < 55), cats, 54)
            if "target" in row and row["target"] is not None:
                targets[b, :m] = np.asarray(row["target"][:m], dtype=np.float32)
            if emb_memmap is not None:
                cand_eidx[b, :m] = np.asarray(row["item_id__embedding_idx"][:m], dtype=np.int64)
            if causal_tab_present[b]:
                causal_row = np.asarray(row["cand_causal_tab"], dtype=np.float32)
                if causal_row.shape != (len(row["item_id"]), 3):
                    raise ValueError(f"Feed {feed_ids[b]} cand_causal_tab must have one 3-channel row per candidate")
                if validate_cold_indicators and not np.isfinite(causal_row).all():
                    raise ValueError(f"Feed {feed_ids[b]} cand_causal_tab must be finite for every candidate")
                cand_causal_tab[b, :m] = causal_row[:m]

        h = h_lens[b]
        if h > 0:
            hist_mask[b, :h] = True
            hist_items = row["history__item_id"][:h]
            try:
                hist_item_id[b, :h] = np.asarray(hist_items, dtype=np.int64)
            except TypeError:  # Null item IDs carry no identity.
                hist_item_id[b, :h] = [-1 if item is None else item for item in hist_items]
            hcats = np.asarray(row["history__category_id"][:h], dtype=np.int64)
            hets = np.asarray(row["history__event_type"][:h], dtype=np.int64)
            hesrc = np.asarray(row["history__event_source"][:h], dtype=np.int64)
            hist_cat[b, :h] = np.where((hcats >= 0) & (hcats < 55), hcats, 54)
            hist_et[b, :h] = np.where((hets >= 0) & (hets <= 10), hets, 11)
            hist_esrc[b, :h] = np.where((hesrc >= 0) & (hesrc <= 31), hesrc, 32)
            if emb_memmap is not None:
                hist_eidx[b, :h] = np.asarray(row["history__item_id__embedding_idx"][:h], dtype=np.int64)

    # Single batched embedding gather across ALL feeds & (cand + hist) in the batch!
    if emb_memmap is not None:
        combined_eidx = np.concatenate([cand_eidx.reshape(-1), hist_eidx.reshape(-1)], axis=0)
        combined_emb = _gather_int8_embeddings(emb_memmap, combined_eidx)
        c_total = bsz * m_pad
        cand_emb = combined_emb[:c_total].reshape(bsz, m_pad, 128)
        hist_emb = combined_emb[c_total:].reshape(bsz, h_pad, 128)
    else:
        cand_emb = np.zeros((bsz, m_pad, 128), dtype=np.float32)
        hist_emb = np.zeros((bsz, h_pad, 128), dtype=np.float32)

    dev = torch.device(device)
    out_dict: dict[str, torch.Tensor] = {
        "feed_id": torch.from_numpy(feed_ids).to(dev),
        "user_id": torch.from_numpy(user_ids).to(dev),
        "cand_item_id": torch.from_numpy(cand_item_id).to(dev),
        "cand_pos": torch.from_numpy(cand_pos).to(dev),
        "cand_f": torch.from_numpy(cand_f).to(dev),
        "cand_emb": torch.from_numpy(cand_emb).to(dev),
        "cand_cat": torch.from_numpy(cand_cat).to(dev),
        "cand_mask": torch.from_numpy(cand_mask).to(dev),
        "targets": torch.from_numpy(targets).to(dev),
        "user_emb": torch.from_numpy(user_emb).to(dev),
        "hist_item_id": torch.from_numpy(hist_item_id).to(dev),
        "hist_emb": torch.from_numpy(hist_emb).to(dev),
        "hist_cat": torch.from_numpy(hist_cat).to(dev),
        "hist_event_type": torch.from_numpy(hist_et).to(dev),
        "hist_event_source": torch.from_numpy(hist_esrc).to(dev),
        "hist_mask": torch.from_numpy(hist_mask).to(dev),
    }
    if corpus_history is not None:
        corpus = corpus_history.lookup_corpus_features(
            corpus_split, None, user_ids, raw_cand_item, raw_cand_cat, cand_mask,
            timestamps=[row.get("timestamp") for row in rows],
            allow_missing_timestamps=allow_missing_timestamps,
        )
        out_dict["cand_corpus_history"] = torch.from_numpy(corpus).to(dev)
    if cand_causal_tab is not None:
        out_dict["cand_causal_tab"] = torch.from_numpy(cand_causal_tab).to(dev)
        if not causal_tab_present.all():
            out_dict["cand_causal_tab_present"] = torch.from_numpy(causal_tab_present).to(dev)
    return out_dict
