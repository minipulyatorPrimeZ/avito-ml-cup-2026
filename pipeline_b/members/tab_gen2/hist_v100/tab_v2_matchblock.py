"""Option V2A Orthogonal LeftLeg Neural Spine: `TAB-v2` (`Modern-T56-MatchBlock` + `PeriodicPLREncoder`).

Upgrades pipeline B's `TAB23/TAB29` sequence-tabular architecture with zero-leak, table-free signals:
1. `PeriodicPLREncoder` over `49` live strict-FP32 features (`0` dead channels on raw V100 streaming):
   - `31` `HeavyTailPreBasis(f1..f5)` channels (`0` clip-at-6 loss, missingness + unwarp + within-feed z);
   - `2` user-item content channels (`cos(c, u)`, `has_cemb`);
   - `7` history-match FP32 summaries (`hist_max_cos`, `hist_top3_mean_cos`, `hist_mean10_cos`,
     `hist_samecat_max_cos`, `hist_deep568_max_cos`, `hist_cat_share`, `cand_in_hist_exact`);
   - `1` `A1` orthogonal residual channel (`cos(c, normalize(u - proj_{h_mean}(u)))`);
   - `8` `x03` intra-feed peer / near-duplicate context channels (`nd_max_cos_peer`, `nd_deg_090`,
     `nd_top5_mean_cos`, `nd_knn_cos_u`, `nd_knn_cos_u_dev`, `nd_knn_f1`, `nd_knn_f1_dev`, `same_cat_share_feed`).
   (Optional `cand_causal_tab` & `sid_id` remain configurable when external tables are attached.)
2. `128-D` `c_unit * u_unit` Hadamard alignment in `cand_id_in` + `same_cat_ch` attention bias & `diff_feat`
   inside `ModernT56MatchBlock` (`MLP(k_c - k_h, k_c * k_h, cos_ch, same_cat_ch, et_emb)` over `event_type 0..10`).
3. Bounded zero-init cold gate guaranteeing exact `0.0` history residual whenever `H == 0`
   (both at initialization and throughout training), plus train-only `pos_bias_delta = nn.Embedding(305, 1)`
   (used strictly inside training loss, `100%` excluded from `forward()` inference).
4. Permutation-equivariant `SetBlocks` candidate interaction (`perm_diff === 0.0`), pure `PureRMSNorm`
   (`0` BatchNorm layers), and `Python 3.11` + `torch 2.5.1+cu124` FP32/FP16/BF16 safety (`< 65504`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

if __package__ in (None, ""):
    from unified_hstu_tab import (  # type: ignore[import-not-found]
        HeavyTailPreBasis,
        PureRMSNorm,
        _compress_causal_tabular_fp32,
        _safe_l2_normalize_fp32,
    )
else:
    from .unified_hstu_tab import (
        HeavyTailPreBasis,
        PureRMSNorm,
        _compress_causal_tabular_fp32,
        _safe_l2_normalize_fp32,
    )


@dataclass
class TABv2Config:
    """Configuration for TABv2Ranker on Tesla V100 (FP32/FP16) and RTX 5060 Ti (BF16)."""

    d_model: int = 192
    key_dim: int = 64
    n_hist_layers: int = 2
    n_match_blocks: int = 3
    n_set_blocks: int = 3
    n_heads: int = 6
    ffn_hidden: int = 576
    top_k_events: int = 16
    plr_bins: int = 16
    plr_freq: int = 8
    plr_feat_hidden: int = 8
    max_hist_len: int = 256
    max_cand_len: int = 304
    emb_dim: int = 128
    num_event_types: int = 12      # 0..10 valid + 11 pad
    num_event_sources: int = 33    # 0..31 valid + 32 pad
    num_categories: int = 56       # 0..54 valid/unknown + 55 pad
    num_sid_clusters: int = 258    # 0..255 Spherical K-Means + 256 no-emb + 257 pad
    cat_emb_dim: int = 16
    event_emb_dim: int = 12
    sid_emb_dim: int = 16
    causal_tab_dim: int = 0        # 0 on self-contained raw streaming (`0` dead channels); set 3 when attached
    use_sid_clusters: bool = False # False on raw streaming (`0` dead rows); set True when SID table attached
    dropout: float = 0.08
    rms_eps: float = 1e-6
    amp_dtype: str = "fp32"        # "fp32" | "fp16" | "bf16"

    n_tabular_features: int = 49  # Base PLR width, including optional corpus history.

    def __post_init__(self) -> None:
        if self.n_tabular_features not in (49, 65):
            raise ValueError(f"Unsupported PLR width {self.n_tabular_features}; expected 49 or 65")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.top_k_events < 1:
            raise ValueError(f"top_k_events must be >= 1, got {self.top_k_events}")
        if self.amp_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError(f"amp_dtype must be 'fp16', 'bf16', or 'fp32', got {self.amp_dtype!r}")

    @classmethod
    def preset_5060ti(cls) -> TABv2Config:
        """Compact M1/M2 wind-tunnel preset for RTX 5060 Ti 16 GB (`d=128`, BF16)."""
        return cls(
            d_model=128,
            key_dim=48,
            n_hist_layers=2,
            n_match_blocks=2,
            n_set_blocks=2,
            n_heads=4,
            ffn_hidden=384,
            top_k_events=16,
            dropout=0.05,
            amp_dtype="bf16",
        )

    @classmethod
    def preset_5060ti_m1(cls) -> TABv2Config:
        return cls.preset_5060ti()

    @classmethod
    def preset_v100(cls) -> TABv2Config:
        """Full V100 Slot #2 orthogonal LeftLeg spine (`d=192, key_dim=64`, default FP32 per #724/#3296)."""
        return cls(
            d_model=192,
            key_dim=64,
            n_hist_layers=2,
            n_match_blocks=3,
            n_set_blocks=3,
            n_heads=6,
            ffn_hidden=576,
            top_k_events=16,
            dropout=0.08,
            amp_dtype="fp32",
        )

    @classmethod
    def preset_v100_full(cls) -> TABv2Config:
        return cls.preset_v100()

    def torch_amp_dtype(self) -> torch.dtype:
        if self.amp_dtype == "fp16":
            return torch.float16
        if self.amp_dtype == "bf16":
            return torch.bfloat16
        return torch.float32


class PeriodicPLREncoder(nn.Module):
    """Strict-FP32 Piecewise-Linear Quantile + Periodic Fourier numerical feature encoder."""

    def __init__(
        self,
        num_features: int,
        out_dim: int,
        *,
        n_bins: int = 16,
        n_freq: int = 8,
        feat_hidden: int = 8,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.out_dim = int(out_dim)
        self.n_bins = int(n_bins)
        self.n_freq = int(n_freq)
        self.feat_hidden = int(feat_hidden)

        init_edges = torch.linspace(-6.0, 6.0, self.n_bins + 1, dtype=torch.float32).unsqueeze(0).repeat(
            self.num_features, 1
        )
        self.register_buffer("bin_edges", init_edges)
        self.register_buffer("quantiles_fitted", torch.tensor(False, dtype=torch.bool))

        self.freq = nn.Parameter(torch.randn(self.num_features, self.n_freq, dtype=torch.float32) * 0.25)
        raw_per_feat = self.n_bins + 2 * self.n_freq
        self.per_feat_weight = nn.Parameter(
            torch.empty(self.num_features, raw_per_feat, self.feat_hidden, dtype=torch.float32)
        )
        self.per_feat_bias = nn.Parameter(torch.zeros(self.num_features, self.feat_hidden, dtype=torch.float32))
        nn.init.xavier_uniform_(self.per_feat_weight, gain=0.8)

        flat_dim = self.num_features * self.feat_hidden
        self.norm = PureRMSNorm(flat_dim, eps=rms_eps)
        self.proj = nn.Linear(flat_dim, self.out_dim, bias=False)

    @torch.no_grad()
    def fit_quantiles(self, features_fp32: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Fit per-feature quantile bin boundaries on a strictly train-only sample."""
        x = features_fp32.detach().float()
        if mask is not None:
            flat_x = x[mask.bool()]
        else:
            flat_x = x.reshape(-1, self.num_features)
        if flat_x.numel() == 0 or flat_x.shape[0] < 4:
            return

        q_grid = torch.linspace(0.0, 1.0, self.n_bins + 1, device=flat_x.device, dtype=torch.float32)
        new_edges = self.bin_edges.clone()
        for j in range(self.num_features):
            col = flat_x[:, j]
            col = col[torch.isfinite(col)]
            if col.numel() < 4:
                continue
            sorted_col, _ = torch.sort(col)
            pos = q_grid * float(sorted_col.numel() - 1)
            lo = pos.floor().long().clamp(0, sorted_col.numel() - 1)
            hi = (lo + 1).clamp(0, sorted_col.numel() - 1)
            frac = pos - lo.float()
            qs = sorted_col[lo] * (1.0 - frac) + sorted_col[hi] * frac
            span = float((qs[-1] - qs[0]).item())
            if span < 1e-2:
                center = float(qs[0].item())
                qs = torch.linspace(center - 0.5, center + 0.5, self.n_bins + 1, device=flat_x.device)
            else:
                ramp = torch.linspace(0.0, 1e-2 * max(1.0, span), self.n_bins + 1, device=flat_x.device)
                qs = qs + ramp
            new_edges[j] = qs.to(new_edges.device)
        self.bin_edges.copy_(new_edges)
        self.quantiles_fitted.fill_(True)

    def forward(self, x: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        """Encode `[B, M, D_num]` -> `[B, M, out_dim]` safely across FP16/BF16/FP32."""
        target_dtype = self.proj.weight.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
            valid = cand_mask.bool()
            x32 = x32 * valid.unsqueeze(-1).float()

            edges_l = self.bin_edges[:, :-1].float()                           # [D, B_bins]
            widths = (self.bin_edges[:, 1:].float() - edges_l).clamp_min(1e-2)
            plr = torch.clamp((x32.unsqueeze(-1) - edges_l) / widths, 0.0, 1.0)

            x_phase = 32.0 * torch.tanh(x32 / 32.0)
            angles = (2.0 * math.pi) * x_phase.unsqueeze(-1) * self.freq.float()
            per = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

            basis = torch.cat([plr, per], dim=-1)                              # [B, M, D, B_bins + 2*F]
            bsz_b, m_b, d_b, f_b = basis.shape
            proj_per_feat = torch.matmul(
                basis.permute(2, 0, 1, 3).reshape(d_b, bsz_b * m_b, f_b),
                self.per_feat_weight.float(),
            ).reshape(d_b, bsz_b, m_b, self.feat_hidden).permute(1, 2, 0, 3)
            emb_per_feat = F.silu(proj_per_feat + self.per_feat_bias.float())
            flat = emb_per_feat.reshape(bsz_b, m_b, -1) * valid.unsqueeze(-1).float()

        normed = self.norm(flat.to(target_dtype))
        return self.proj(normed) * cand_mask.bool().unsqueeze(-1).to(target_dtype)


class _SelfSetBlock(nn.Module):
    """Pre-RMSNorm QK-RMSNorm self-attention + SwiGLU block (used for History & SetBlocks)."""

    def __init__(self, cfg: TABv2Config, res_scale: float, *, use_cosine_bias: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.res_scale = float(res_scale)
        self.use_cosine_bias = bool(use_cosine_bias)

        self.attn_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = PureRMSNorm(self.head_dim, eps=cfg.rms_eps)
        self.k_norm = PureRMSNorm(self.head_dim, eps=cfg.rms_eps)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

        if self.use_cosine_bias:
            self.cos_head_scale = nn.Parameter(torch.full((self.n_heads, 1, 1), 0.25, dtype=torch.float32))
        else:
            self.register_parameter("cos_head_scale", None)

        self.ffn_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ffn_gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_hidden, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.ffn_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        unit_embs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        if seq_len == 0:
            return x
        valid = token_mask.bool()
        row_valid = valid.unsqueeze(-1).to(x.dtype)
        pair_mask = valid.unsqueeze(1).unsqueeze(2) & valid.unsqueeze(1).unsqueeze(3)  # [B, 1, S, S]

        h = self.attn_norm(x)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scale = 1.0 / math.sqrt(float(self.head_dim))
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            if self.use_cosine_bias and unit_embs is not None:
                cos_mat = torch.matmul(unit_embs.float(), unit_embs.float().transpose(-2, -1)).unsqueeze(1)
                eye = torch.eye(seq_len, dtype=torch.bool, device=x.device)[None, None, :, :]
                cos_off = cos_mat.masked_fill(eye, 0.0)
                logits = logits + self.cos_head_scale.float().unsqueeze(0) * cos_off

            row_has_key = pair_mask.any(dim=-1, keepdim=True)
            safe_logits = logits.masked_fill(~pair_mask, -1e9)
            probs = torch.softmax(safe_logits, dim=-1)
            weights = torch.where(row_has_key, probs, torch.zeros_like(probs)).masked_fill(~pair_mask, 0.0)
            ctx_f32 = torch.matmul(weights, v.float())

        ctx = ctx_f32.to(h.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.res_scale * (self.attn_drop(self.o_proj(ctx)) * row_valid)

        f_in = self.ffn_norm(x)
        gate, up = self.ffn_gate_up(f_in).chunk(2, dim=-1)
        act = F.silu(gate.float()).mul(up.float()).clamp(-32768.0, 32768.0).to(f_in.dtype)
        x = (x + self.res_scale * (self.ffn_drop(self.ffn_down(act)) * row_valid)) * row_valid
        return x


class ModernT56MatchBlock(nn.Module):
    """Top-16 event/recency/category-aware retrieval with `MLP(k_c - k_h)` + `cos(c, h)` + `H==0` zero gate."""

    def __init__(self, cfg: TABv2Config, res_scale: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.key_dim = cfg.key_dim
        self.top_k = cfg.top_k_events
        self.res_scale = float(res_scale)

        self.c_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.h_norm = PureRMSNorm(cfg.d_model, eps=cfg.rms_eps)

        self.q_cand = nn.Linear(cfg.d_model, cfg.key_dim, bias=False)
        self.k_cand = nn.Linear(cfg.d_model, cfg.key_dim, bias=False)
        self.k_hist = nn.Linear(cfg.d_model, cfg.key_dim, bias=False)
        self.v_hist = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_key_norm = PureRMSNorm(cfg.key_dim, eps=cfg.rms_eps)
        self.c_key_norm = PureRMSNorm(cfg.key_dim, eps=cfg.rms_eps)
        self.h_key_norm = PureRMSNorm(cfg.key_dim, eps=cfg.rms_eps)

        self.cos_bias_weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.same_cat_bias_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.recency_slope = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.et_attn_bias = nn.Embedding(cfg.num_event_types, 1)
        self.et_diff_emb = nn.Embedding(cfg.num_event_types, cfg.event_emb_dim)

        # MLP(k_c - k_h, k_c * k_h, cos(c, h), same_cat(c, h), et_emb):
        diff_in_dim = 2 * cfg.key_dim + 2 + cfg.event_emb_dim
        diff_hidden = max(64, cfg.d_model)
        self.diff_norm = PureRMSNorm(diff_in_dim, eps=cfg.rms_eps)
        self.diff_fc1 = nn.Linear(diff_in_dim, diff_hidden, bias=True)
        self.diff_fc2 = nn.Linear(diff_hidden, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        self.cold_gate_proj = nn.Linear(2, cfg.d_model, bias=True)
        nn.init.zeros_(self.cold_gate_proj.weight)
        nn.init.zeros_(self.cold_gate_proj.bias)

    def compute_match_residual(
        self,
        x_c: torch.Tensor,
        x_h: torch.Tensor,
        *,
        cand_unit: torch.Tensor,
        hist_unit: torch.Tensor,
        cand_cat: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_event_type: torch.Tensor,
        cand_mask: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute history-to-candidate difference-retrieval residual (`0.0` whenever `H_valid == 0`)."""
        bsz, m_len, d_model = x_c.shape
        h_len = x_h.shape[1]
        c_valid = cand_mask.bool()
        h_valid = hist_mask.bool()

        if h_len == 0 or not bool(h_valid.any()):
            return torch.zeros_like(x_c)

        has_any_hist = h_valid.any(dim=1, keepdim=True)                        # [B, 1] bool
        h_cnt = h_valid.float().sum(dim=1, keepdim=True)                       # [B, 1]

        c_in = self.c_norm(x_c)
        h_in = self.h_norm(x_h)

        qc = self.q_key_norm(self.q_cand(c_in))                                # [B, M, K_d]
        kc = self.c_key_norm(self.k_cand(c_in))                                # [B, M, K_d]
        kh = self.h_key_norm(self.k_hist(h_in))                                # [B, H, K_d]
        vh = self.v_hist(h_in)                                                 # [B, H, D]

        et_clamped = hist_event_type.long().clamp(0, self.cfg.num_event_types - 1)
        et_bias = self.et_attn_bias(et_clamped).squeeze(-1)                    # [B, H]
        pos_frac = torch.arange(h_len, device=x_c.device, dtype=torch.float32).unsqueeze(0) / float(
            max(1, self.cfg.max_hist_len)
        )

        k_sel = min(self.top_k, h_len)
        with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
            scale = 1.0 / math.sqrt(float(self.key_dim))
            qk_sim = torch.matmul(qc.float(), kh.float().transpose(-2, -1)) * scale
            cos_ch = torch.matmul(cand_unit.float(), hist_unit.float().transpose(-2, -1))
            pair_ok = c_valid.unsqueeze(2) & h_valid.unsqueeze(1)              # [B, M, H]
            c_cat_l = cand_cat.long()
            h_cat_l = hist_cat.long()
            same_cat_ch = (
                (c_cat_l.unsqueeze(2) == h_cat_l.unsqueeze(1))
                & (c_cat_l.unsqueeze(2) >= 0)
                & (c_cat_l.unsqueeze(2) < 54)
                & pair_ok
            ).float()

            sim = (
                qk_sim
                + self.cos_bias_weight.float() * cos_ch
                + self.same_cat_bias_weight.float() * same_cat_ch
                + et_bias.float().unsqueeze(1)
                - self.recency_slope.float().abs() * pos_frac.unsqueeze(1)
            )
            masked_sim = sim.masked_fill(~pair_ok, -1e9)
            top_sim, top_idx = torch.topk(masked_sim, k=k_sel, dim=-1, largest=True, sorted=True)  # [B, M, k_sel]
            top_valid = torch.gather(pair_ok, dim=2, index=top_idx)            # [B, M, k_sel]
            top_cos = torch.gather(cos_ch, dim=2, index=top_idx).unsqueeze(-1) # [B, M, k_sel, 1]
            top_same_cat = torch.gather(same_cat_ch, dim=2, index=top_idx).unsqueeze(-1)

            row_has = top_valid.any(dim=-1, keepdim=True)
            top_probs = torch.softmax(top_sim.masked_fill(~top_valid, -1e9), dim=-1)
            attn_w = torch.where(row_has, top_probs, torch.zeros_like(top_probs)).masked_fill(~top_valid, 0.0)

        flat_idx_kd = top_idx.reshape(bsz, m_len * k_sel, 1).expand(bsz, m_len * k_sel, self.key_dim)
        kh_top = torch.gather(kh, dim=1, index=flat_idx_kd).view(bsz, m_len, k_sel, self.key_dim)

        flat_idx_d = top_idx.reshape(bsz, m_len * k_sel, 1).expand(bsz, m_len * k_sel, d_model)
        vh_top = torch.gather(vh, dim=1, index=flat_idx_d).view(bsz, m_len, k_sel, d_model)

        et_top_ids = torch.gather(et_clamped, dim=1, index=top_idx.reshape(bsz, m_len * k_sel)).view(bsz, m_len, k_sel)
        et_top_emb = self.et_diff_emb(et_top_ids)                              # [B, M, k_sel, E_et]

        proj_dtype = self.diff_fc1.weight.dtype
        with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
            kc_exp = kc.float().unsqueeze(2)
            kh_f32 = kh_top.float()
            diff_vec = kc_exp - kh_f32
            prod_vec = (kc_exp * kh_f32).clamp(-64.0, 64.0)
            diff_feat = torch.cat([diff_vec, prod_vec, top_cos, top_same_cat, et_top_emb.float()], dim=-1)
            diff_feat = diff_feat * top_valid.unsqueeze(-1).float()

        diff_h = F.silu(self.diff_fc1(self.diff_norm(diff_feat.to(proj_dtype))))
        diff_msg = self.diff_fc2(diff_h)                                       # [B, M, k_sel, D]

        with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
            combined_msg = (vh_top.float() + diff_msg.float()) * top_valid.unsqueeze(-1).float()
            pooled_f32 = (attn_w.unsqueeze(-1) * combined_msg).sum(dim=2)      # [B, M, D]

        raw_out = self.drop(self.out_proj(pooled_f32.to(proj_dtype)))

        with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
            deep_cnt = (h_valid & (hist_event_type >= 5) & (hist_event_type <= 10)).float().sum(dim=1, keepdim=True)
            gate_in = torch.cat(
                [
                    torch.log1p(h_cnt) / math.log1p(float(self.cfg.max_hist_len)),
                    deep_cnt / h_cnt.clamp_min(1.0),
                ],
                dim=-1,
            ) * has_any_hist.float()
        gate = torch.tanh(self.cold_gate_proj(gate_in.to(proj_dtype)).float()).to(x_c.dtype)  # [B, D]
        active_mask = (has_any_hist.unsqueeze(-1) & c_valid.unsqueeze(-1)).to(x_c.dtype)
        return raw_out.to(x_c.dtype) * gate.unsqueeze(1) * active_mask

    def forward(
        self,
        x_c: torch.Tensor,
        x_h: torch.Tensor,
        *,
        cand_unit: torch.Tensor,
        hist_unit: torch.Tensor,
        cand_cat: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_event_type: torch.Tensor,
        cand_mask: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        res = self.compute_match_residual(
            x_c,
            x_h,
            cand_unit=cand_unit,
            hist_unit=hist_unit,
            cand_cat=cand_cat,
            hist_cat=hist_cat,
            hist_event_type=hist_event_type,
            cand_mask=cand_mask,
            hist_mask=hist_mask,
        )
        c_row = cand_mask.bool().unsqueeze(-1).to(x_c.dtype)
        return (x_c + self.res_scale * res) * c_row


class TABv2Ranker(nn.Module):
    """Permutation-equivariant `Modern-T56-MatchBlock` + `PeriodicPLREncoder` + `x03` peer-context ranker."""

    IN_FORWARD_MATCH_PEER_DIM: int = 16  # 7 hist-match + 1 A1 residual + 8 x03 peer context

    def __init__(self, cfg: TABv2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TABv2Config.preset_v100()
        c = self.cfg

        self.heavy_tail = HeavyTailPreBasis(n_features=5)
        extra_tab_dim = 2 * max(0, int(c.causal_tab_dim))
        num_cont_dim = c.n_tabular_features + extra_tab_dim
        self.plr_encoder = PeriodicPLREncoder(
            num_features=num_cont_dim,
            out_dim=c.d_model,
            n_bins=c.plr_bins,
            n_freq=c.plr_freq,
            feat_hidden=c.plr_feat_hidden,
            rms_eps=c.rms_eps,
        )

        self.cat_emb = nn.Embedding(c.num_categories, c.cat_emb_dim)
        self.et_emb = nn.Embedding(c.num_event_types, c.event_emb_dim)
        self.esrc_emb = nn.Embedding(c.num_event_sources, c.event_emb_dim)
        self.sid_emb = nn.Embedding(c.num_sid_clusters, c.sid_emb_dim) if c.use_sid_clusters else None
        self.hist_pos_emb = nn.Embedding(c.max_hist_len, c.event_emb_dim)

        sid_add = c.sid_emb_dim if c.use_sid_clusters else 0
        hist_raw_dim = 2 * c.emb_dim + 3 + c.cat_emb_dim + 3 * c.event_emb_dim + sid_add
        self.hist_in_norm = PureRMSNorm(hist_raw_dim, eps=c.rms_eps)
        self.hist_in_proj = nn.Linear(hist_raw_dim, c.d_model, bias=False)

        # Includes 128-D Hadamard `c_unit * u_unit` alongside `c_unit`, `u_unit`, and `cat_emb`!
        cand_id_dim = 3 * c.emb_dim + c.cat_emb_dim + sid_add
        self.cand_id_norm = PureRMSNorm(cand_id_dim, eps=c.rms_eps)
        self.cand_id_proj = nn.Linear(cand_id_dim, c.d_model, bias=False)

        hist_res_scale = 1.0 / math.sqrt(max(1.0, 2.0 * float(c.n_hist_layers)))
        self.hist_blocks = nn.ModuleList(
            [_SelfSetBlock(c, res_scale=hist_res_scale, use_cosine_bias=False) for _ in range(c.n_hist_layers)]
        )

        total_cand_depth = max(1, c.n_match_blocks + c.n_set_blocks)
        cand_res_scale = 1.0 / math.sqrt(2.0 * float(total_cand_depth))
        self.match_blocks = nn.ModuleList(
            [ModernT56MatchBlock(c, res_scale=cand_res_scale) for _ in range(c.n_match_blocks)]
        )
        self.set_blocks = nn.ModuleList(
            [_SelfSetBlock(c, res_scale=cand_res_scale, use_cosine_bias=True) for _ in range(c.n_set_blocks)]
        )

        self.final_norm = PureRMSNorm(c.d_model, eps=c.rms_eps)
        head_hidden = max(32, c.d_model // 2)
        self.score_mlp = nn.Sequential(
            nn.Linear(c.d_model, head_hidden, bias=True),
            nn.SiLU(),
            PureRMSNorm(head_hidden, eps=c.rms_eps),
        )
        self.score_out = nn.Linear(head_hidden, 1, bias=True)
        # Train-only residual position bias delta (added ONLY in training loss alongside log(PROPENSITY_MH_305);
        # NEVER referenced in `forward()`, keeping val/test logits 100% position-bias-free!).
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
        for mb in self.match_blocks:
            nn.init.zeros_(mb.cold_gate_proj.weight)
            nn.init.zeros_(mb.cold_gate_proj.bias)
        nn.init.zeros_(self.pos_bias_delta.weight)

    def build_continuous_features(
        self,
        cand_f: torch.Tensor,
        cand_emb: torch.Tensor,
        user_emb: torch.Tensor,
        cand_mask: torch.Tensor,
        cand_causal_tab: torch.Tensor | None = None,
        *,
        cand_cat: torch.Tensor | None = None,
        cand_item_id: torch.Tensor | None = None,
        hist_emb: torch.Tensor | None = None,
        hist_cat: torch.Tensor | None = None,
        hist_event_type: torch.Tensor | None = None,
        hist_item_id: torch.Tensor | None = None,
        hist_mask: torch.Tensor | None = None,
        cand_corpus_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct the 49- or 65-column FP32 input for the PLR encoder.

        All 16 history-match, `A1` residual, and `x03` peer-context features are strictly permutation-equivariant
        across valid candidates and mask missing embeddings with `-inf` so missing vectors NEVER beat negative cosines.
        """
        bsz, m_len, _ = cand_f.shape
        dev = cand_f.device
        c_mask_b = cand_mask.bool()
        u_unit = _safe_l2_normalize_fp32(user_emb)
        c_unit = _safe_l2_normalize_fp32(cand_emb, mask=c_mask_b)

        if hist_emb is not None and hist_mask is not None and hist_emb.shape[1] > 0:
            h_mask_b = hist_mask.bool()
            h_unit = _safe_l2_normalize_fp32(hist_emb, mask=h_mask_b)
        else:
            h_mask_b = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)
            h_unit = torch.zeros((bsz, 0, self.cfg.emb_dim), dtype=torch.float32, device=dev)

        ht = self.heavy_tail(cand_f, cand_mask=c_mask_b)                       # [B, M, 31]

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            zeros1 = torch.zeros((bsz, m_len, 1), dtype=torch.float32, device=dev)
            has_cemb_b = c_mask_b & (c_unit.abs().amax(dim=-1) > 1e-6)         # [B, M] bool
            has_uemb_b = u_unit.abs().amax(dim=-1, keepdim=True) > 1e-6        # [B, 1] bool
            has_cemb = has_cemb_b.unsqueeze(-1).float()
            cos_cu = (c_unit * u_unit.unsqueeze(1)).sum(dim=-1, keepdim=True) * (
                has_cemb_b & has_uemb_b
            ).unsqueeze(-1).float()

            # --- 1. 7 History-Match FP32 Summaries + 1 A1 Orthogonal Residual ---
            h_len = h_unit.shape[1]
            if h_len > 0 and bool(h_mask_b.any()):
                has_hemb_b = h_mask_b & (h_unit.abs().amax(dim=-1) > 1e-6)     # [B, H] bool
                cos_ch = torch.matmul(c_unit, h_unit.transpose(-2, -1))        # [B, M, H]
                emb_pair = has_cemb_b.unsqueeze(2) & has_hemb_b.unsqueeze(1)   # [B, M, H]

                has_any_hemb = emb_pair.any(dim=-1, keepdim=True)
                hist_max_cos = torch.where(
                    has_any_hemb,
                    cos_ch.masked_fill(~emb_pair, -float("inf")).amax(dim=-1, keepdim=True),
                    zeros1,
                )

                k3 = min(3, h_len)
                t3_vals, t3_idx = torch.topk(cos_ch.masked_fill(~emb_pair, -1e9), k=k3, dim=-1)
                t3_ok = torch.gather(emb_pair, 2, t3_idx).float()
                hist_top3_mean_cos = (t3_vals.masked_fill(t3_ok == 0.0, 0.0) * t3_ok).sum(
                    dim=-1, keepdim=True
                ) / t3_ok.sum(dim=-1, keepdim=True).clamp_min(1.0)

                r10 = min(10, h_len)
                emb_pair_10 = emb_pair[:, :, :r10].float()
                hist_mean10_cos = (cos_ch[:, :, :r10] * emb_pair_10).sum(dim=-1, keepdim=True) / emb_pair_10.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1.0)

                if cand_cat is not None and hist_cat is not None:
                    c_cat_l = cand_cat.long()
                    h_cat_l = hist_cat.long()
                    same_cat_valid = (
                        c_mask_b.unsqueeze(2)
                        & h_mask_b.unsqueeze(1)
                        & (c_cat_l.unsqueeze(2) == h_cat_l.unsqueeze(1))
                        & (c_cat_l.unsqueeze(2) >= 0)
                        & (c_cat_l.unsqueeze(2) < 54)
                    )
                    same_cat_emb = emb_pair & same_cat_valid
                    hist_samecat_max_cos = torch.where(
                        same_cat_emb.any(dim=-1, keepdim=True),
                        cos_ch.masked_fill(~same_cat_emb, -float("inf")).amax(dim=-1, keepdim=True),
                        zeros1,
                    )
                    hist_cat_share = same_cat_valid.float().sum(dim=-1, keepdim=True) / h_mask_b.float().sum(
                        dim=1, keepdim=True
                    ).unsqueeze(-1).clamp_min(1.0)
                else:
                    hist_samecat_max_cos = zeros1
                    hist_cat_share = zeros1

                if hist_event_type is not None:
                    et_l = hist_event_type.long()
                    deep568 = ((et_l == 5) | (et_l == 6) | (et_l == 8)).unsqueeze(1) & emb_pair
                    hist_deep568_max_cos = torch.where(
                        deep568.any(dim=-1, keepdim=True),
                        cos_ch.masked_fill(~deep568, -float("inf")).amax(dim=-1, keepdim=True),
                        zeros1,
                    )
                else:
                    hist_deep568_max_cos = zeros1

                if cand_item_id is not None and hist_item_id is not None:
                    ci_l = cand_item_id.long()
                    hi_l = hist_item_id.long()
                    exact_match = (
                        (ci_l.unsqueeze(2) == hi_l.unsqueeze(1))
                        & c_mask_b.unsqueeze(2)
                        & h_mask_b.unsqueeze(1)
                        & (ci_l.unsqueeze(2) > 0)
                    )
                    cand_in_hist_exact = exact_match.any(dim=-1, keepdim=True).float()
                else:
                    cand_in_hist_exact = zeros1

                # A1 orthogonal residual: r_u = u_unit - (u_unit · h_mean_unit) * h_mean_unit
                h_emb_cnt = has_hemb_b.float().sum(dim=1, keepdim=True)
                h_mean = (h_unit * has_hemb_b.unsqueeze(-1).float()).sum(dim=1) / h_emb_cnt.clamp_min(1.0)
                h_mean_unit = _safe_l2_normalize_fp32(h_mean)
                proj = (u_unit * h_mean_unit).sum(dim=-1, keepdim=True)
                r_u_unit = _safe_l2_normalize_fp32(u_unit - proj * h_mean_unit)
                cos_c_ru = (c_unit * r_u_unit.unsqueeze(1)).sum(dim=-1, keepdim=True) * (
                    has_cemb_b & has_uemb_b
                ).unsqueeze(-1).float()
            else:
                hist_max_cos = zeros1
                hist_top3_mean_cos = zeros1
                hist_mean10_cos = zeros1
                hist_samecat_max_cos = zeros1
                hist_deep568_max_cos = zeros1
                hist_cat_share = zeros1
                cand_in_hist_exact = zeros1
                cos_c_ru = cos_cu

            # --- 2. 8 `x03` Intra-Feed Peer / Near-Duplicate Context Features ---
            cos_cc = torch.matmul(c_unit, c_unit.transpose(-2, -1))            # [B, M, M]
            not_diag = ~torch.eye(m_len, dtype=torch.bool, device=dev).unsqueeze(0)
            peer_emb_ok = has_cemb_b.unsqueeze(2) & has_cemb_b.unsqueeze(1) & not_diag
            has_any_peer = peer_emb_ok.any(dim=-1, keepdim=True)

            nd_max_cos_peer = torch.where(
                has_any_peer,
                cos_cc.masked_fill(~peer_emb_ok, -float("inf")).amax(dim=-1, keepdim=True),
                zeros1,
            )
            nd_deg_090 = torch.log1p(((cos_cc > 0.90) & peer_emb_ok).float().sum(dim=-1, keepdim=True))

            if m_len > 1:
                k5 = min(5, m_len - 1)
                t5_vals, t5_idx = torch.topk(cos_cc.masked_fill(~peer_emb_ok, -1e9), k=k5, dim=-1)
                t5_ok = torch.gather(peer_emb_ok, 2, t5_idx).float()
                nd_top5_mean_cos = (t5_vals.masked_fill(t5_ok == 0.0, 0.0) * t5_ok).sum(
                    dim=-1, keepdim=True
                ) / t5_ok.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                nd_top5_mean_cos = zeros1

            knn_logits = (20.0 * cos_cc).masked_fill(~peer_emb_ok, -1e9)
            knn_probs = torch.softmax(knn_logits, dim=-1)
            knn_w = torch.where(has_any_peer, knn_probs, torch.zeros_like(knn_probs)).masked_fill(~peer_emb_ok, 0.0)

            nd_knn_cos_u = (knn_w.double() @ cos_cu.double()).float()
            nd_knn_cos_u_dev = (cos_cu - nd_knn_cos_u) * has_any_peer.float()

            f1_clean = (
                torch.nan_to_num(cand_f[..., 0:1].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(-10.0, 10.0)
                * c_mask_b.unsqueeze(-1).float()
            )
            nd_knn_f1 = (knn_w.double() @ f1_clean.double()).float()
            nd_knn_f1_dev = (f1_clean - nd_knn_f1) * has_any_peer.float()

            if cand_cat is not None:
                cc_l = cand_cat.long()
                same_cat_cc = (
                    c_mask_b.unsqueeze(2)
                    & c_mask_b.unsqueeze(1)
                    & (cc_l.unsqueeze(2) == cc_l.unsqueeze(1))
                    & (cc_l.unsqueeze(2) >= 0)
                    & (cc_l.unsqueeze(2) < 54)
                )
                same_cat_share_feed = same_cat_cc.float().sum(dim=-1, keepdim=True) / c_mask_b.float().sum(
                    dim=1, keepdim=True
                ).unsqueeze(-1).clamp_min(1.0)
            else:
                same_cat_share_feed = zeros1

            parts = [
                ht,
                cos_cu,
                has_cemb,
                hist_max_cos,
                hist_top3_mean_cos,
                hist_mean10_cos,
                hist_samecat_max_cos,
                hist_deep568_max_cos,
                hist_cat_share,
                cand_in_hist_exact,
                cos_c_ru,
                nd_max_cos_peer,
                nd_deg_090,
                nd_top5_mean_cos,
                nd_knn_cos_u,
                nd_knn_cos_u_dev,
                nd_knn_f1,
                nd_knn_f1_dev,
                same_cat_share_feed,
            ]
            if self.cfg.n_tabular_features == 65:
                if cand_corpus_history is None or cand_corpus_history.shape != (bsz, m_len, 16):
                    raise ValueError("65-feature TABv2 requires cand_corpus_history shaped [B, M, 16]")
                parts.append(cand_corpus_history.float())
            if self.cfg.causal_tab_dim > 0:
                if cand_causal_tab is None:
                    cand_causal_tab = torch.zeros(
                        (bsz, m_len, self.cfg.causal_tab_dim), dtype=torch.float32, device=dev
                    )
                parts.append(_compress_causal_tabular_fp32(cand_causal_tab, c_mask_b))

            cont = torch.cat(parts, dim=-1) * c_mask_b.unsqueeze(-1).float()
        return cont, c_unit, u_unit, h_unit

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
        cand_item_id: torch.Tensor | None = None,
        hist_item_id: torch.Tensor | None = None,
        cand_causal_tab: torch.Tensor | None = None,
        cand_corpus_history: torch.Tensor | None = None,
        cand_sid_id: torch.Tensor | None = None,
        hist_sid_id: torch.Tensor | None = None,
        return_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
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

        cont_fp32, c_unit, u_unit, h_unit = self.build_continuous_features(
            cand_f=cand_f,
            cand_emb=cand_emb,
            user_emb=user_emb,
            cand_mask=c_mask_b,
            cand_causal_tab=cand_causal_tab,
            cand_corpus_history=cand_corpus_history,
            cand_cat=cand_cat,
            cand_item_id=cand_item_id,
            hist_emb=hist_emb,
            hist_cat=hist_cat,
            hist_event_type=hist_event_type,
            hist_item_id=hist_item_id,
            hist_mask=h_mask_b,
        )

        # 1. Encode History Stream [B, H, d_model]
        proj_dtype = self.hist_in_proj.weight.dtype
        if h_len > 0 and bool(h_mask_b.any()):
            h_cat_idx = hist_cat.long().clamp(0, c.num_categories - 1)
            h_et_idx = hist_event_type.long().clamp(0, c.num_event_types - 1)
            h_es_idx = hist_event_source.long().clamp(0, c.num_event_sources - 1)
            pos_ids = torch.arange(h_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, h_len)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                u_exp_h = u_unit.unsqueeze(1).expand(bsz, h_len, c.emb_dim)
                cos_hu = (h_unit * u_exp_h).sum(dim=-1, keepdim=True)
                has_hemb = (h_unit.abs().amax(dim=-1, keepdim=True) > 1e-6).float()
                recency = torch.pow(
                    torch.tensor(0.92, device=dev, dtype=torch.float32),
                    pos_ids.float(),
                ).unsqueeze(-1) * h_mask_b.unsqueeze(-1).float()

            h_in_parts = [
                h_unit.to(proj_dtype),
                u_exp_h.to(proj_dtype),
                cos_hu.to(proj_dtype),
                has_hemb.to(proj_dtype),
                recency.to(proj_dtype),
                self.cat_emb(h_cat_idx),
                self.et_emb(h_et_idx),
                self.esrc_emb(h_es_idx),
            ]
            if self.sid_emb is not None:
                h_sid_idx = (
                    torch.full((bsz, h_len), c.num_sid_clusters - 1, dtype=torch.long, device=dev)
                    if hist_sid_id is None
                    else hist_sid_id.long().clamp(0, c.num_sid_clusters - 1)
                )
                h_in_parts.append(self.sid_emb(h_sid_idx))
            h_in_parts.append(self.hist_pos_emb(pos_ids))

            h_cat_in = torch.cat(h_in_parts, dim=-1)
            x_h = self.hist_in_proj(self.hist_in_norm(h_cat_in)) * h_mask_b.unsqueeze(-1).to(proj_dtype)
            for hblk in self.hist_blocks:
                x_h = hblk(x_h, h_mask_b)
        else:
            x_h = torch.zeros((bsz, h_len, c.d_model), dtype=proj_dtype, device=dev)

        # 2. Encode Candidate Stream [B, M, d_model] (with 128-D c_unit * u_unit Hadamard; 100% perm-equivariant!)
        c_cat_idx = cand_cat.long().clamp(0, c.num_categories - 1)
        u_exp_c = u_unit.unsqueeze(1).expand(bsz, m_len, c.emb_dim)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hadamard_cu = (c_unit * u_exp_c).to(proj_dtype)

        c_id_parts = [
            c_unit.to(proj_dtype),
            u_exp_c.to(proj_dtype),
            hadamard_cu,
            self.cat_emb(c_cat_idx),
        ]
        if self.sid_emb is not None:
            c_sid_idx = (
                torch.full((bsz, m_len), c.num_sid_clusters - 1, dtype=torch.long, device=dev)
                if cand_sid_id is None
                else cand_sid_id.long().clamp(0, c.num_sid_clusters - 1)
            )
            c_id_parts.append(self.sid_emb(c_sid_idx))
        c_id_in = torch.cat(c_id_parts, dim=-1)

        x_c = (
            self.plr_encoder(cont_fp32, c_mask_b)
            + self.cand_id_proj(self.cand_id_norm(c_id_in))
        ) * c_mask_b.unsqueeze(-1).to(proj_dtype)

        # 3. Interleaved ModernT56MatchBlocks & SetBlocks
        n_stages = max(len(self.match_blocks), len(self.set_blocks))
        last_match_res = torch.zeros_like(x_c)
        for idx in range(n_stages):
            if idx < len(self.match_blocks):
                mb = self.match_blocks[idx]
                last_match_res = mb.compute_match_residual(
                    x_c,
                    x_h,
                    cand_unit=c_unit,
                    hist_unit=h_unit,
                    cand_cat=cand_cat,
                    hist_cat=hist_cat,
                    hist_event_type=hist_event_type,
                    cand_mask=c_mask_b,
                    hist_mask=h_mask_b,
                )
                x_c = (x_c + mb.res_scale * last_match_res) * c_mask_b.unsqueeze(-1).to(x_c.dtype)
            if idx < len(self.set_blocks):
                x_c = self.set_blocks[idx](x_c, c_mask_b, unit_embs=c_unit)

        x_c_out = self.final_norm(x_c)
        hidden = self.score_mlp(x_c_out)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scores = F.linear(hidden.float(), self.score_out.weight.float(), self.score_out.bias.float()).squeeze(-1)
            scores = scores * c_mask_b.float()

        if return_states:
            return scores, {
                "x_h_out": x_h,
                "x_c_out": x_c_out,
                "last_match_residual": last_match_res,
                "cand_embs_unit": c_unit,
            }
        return scores
