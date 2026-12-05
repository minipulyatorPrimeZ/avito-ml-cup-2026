"""Density- and margin-gated Per-Positive SoftClone-OvN listwise loss.

Eliminates `non_dup` bleed observed with un-gated SoftClone:
- Duplicate-degree density gate per positive `p`:
    `n_p = sum_{k != p, valid(k)} 1[cat_p == cat_k & cat_p >= 0 & cos(e_p, e_k) > cos_thresh]`
    `g_p = clip((n_p - min_dup_deg) / 2.0, 0.0, 1.0)`
  When `n_p <= min_dup_deg` (default `2.0`, i.e., `non_dup` feeds `nd <= 2`), `g_p === 0.0`,
  yielding `w_{p,j} === 1.0` and exact `0.0e+00` loss AND gradient bit-identity vs pure `OvN`.
- Detached score-margin gate per pair `(p, j)`:
    `q_{p,j} = clip(1.0 - |stop_grad(s_p - s_j)|, 0.0, 1.0)`
  Only near-tied clones (`|s_p - s_j| < 1.0`) are down-weighted toward `alpha`:
    `w_{p,j} = 1.0 - (1.0 - alpha) * g_p * q_{p,j} * 1[is_clone(p, j)]`
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    from unified_hstu_tab import _safe_l2_normalize_fp32  # type: ignore[import-not-found]
else:
    from .unified_hstu_tab import _safe_l2_normalize_fp32


def gated_per_pos_softclone_ovn_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    cand_cats: torch.Tensor,
    cand_embs_unit: torch.Tensor,
    alpha: float = 0.25,
    cos_thresh: float = 0.93,
    min_dup_deg: float = 2.0,
    *,
    pos_offset: torch.Tensor | None = None,
    pos_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strict-FP32 density + detached-margin gated Per-Positive SoftClone-OvN loss.

    Guarantees exact ``0.0e+00`` loss and gradient identity vs pure ``OvN`` (`alpha=1.0`)
    on every ``non_dup`` feed where ``n_p <= min_dup_deg``.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if min_dup_deg < 0.0:
        raise ValueError(f"min_dup_deg must be >= 0, got {min_dup_deg}")

    with torch.amp.autocast(device_type=scores.device.type, enabled=False):
        s = scores.float()
        if pos_offset is not None:
            s = s + pos_offset.float()

        valid = cand_mask.bool()
        is_pos = valid & (targets.float() > 0.5)
        is_neg = valid & (targets.float() <= 0.5)

        bsz, m_len = s.shape
        has_pos = is_pos.any(dim=1)
        has_neg = is_neg.any(dim=1)
        active_feed = has_pos & has_neg

        if not bool(active_feed.any()) or m_len <= 1:
            return (s * 0.0).sum()

        if alpha == 1.0:
            log_w = torch.zeros((bsz, m_len, m_len), dtype=torch.float32, device=s.device)
        else:
            e_unit = _safe_l2_normalize_fp32(cand_embs_unit, mask=valid)
            cos_mat = torch.matmul(e_unit, e_unit.transpose(-2, -1))                       # [B, M, M]
            cats = cand_cats.long()
            same_cat = (cats.unsqueeze(2) == cats.unsqueeze(1)) & (cats.unsqueeze(2) >= 0)
            not_self = ~torch.eye(m_len, dtype=torch.bool, device=s.device).unsqueeze(0)
            valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1) & not_self
            is_clone = valid_pair & same_cat & (cos_mat > float(cos_thresh))              # [B, p, j]

            # Near-duplicate neighbor degree n_p of candidate p inside the valid slate:
            n_p = is_clone.float().sum(dim=-1)                                            # [B, p]
            g_p = torch.clamp((n_p - float(min_dup_deg)) / 2.0, min=0.0, max=1.0)         # [B, p]

            # Stop-gradient score-margin gate q_{p,j} = clip(1 - |sg(s_p - s_j)|, 0, 1):
            s_det = s.detach()
            q_pj = torch.clamp(
                1.0 - (s_det.unsqueeze(2) - s_det.unsqueeze(1)).abs(),
                min=0.0,
                max=1.0,
            )                                                                             # [B, p, j]

            gate_active = (g_p.unsqueeze(-1) > 0.0) & is_clone & (q_pj > 0.0)
            w_pj = 1.0 - (1.0 - float(alpha)) * g_p.unsqueeze(-1) * q_pj * is_clone.float()
            # Exact bitwise 0.0 whenever gate_active is False (e.g. all n_p <= min_dup_deg!).
            log_w = torch.where(gate_active, torch.log(w_pj.clamp_min(1e-6)), torch.zeros_like(w_pj))

        neg_pair_mask = is_pos.unsqueeze(2) & is_neg.unsqueeze(1)                         # [B, p, j]
        row_active = is_pos & active_feed.unsqueeze(1)                                    # [B, p]
        neg_logits = s.unsqueeze(1) + log_w                                               # [B, p, j]
        safe_neg_logits = torch.where(neg_pair_mask, neg_logits, torch.full_like(neg_logits, -float("inf")))
        safe_neg_logits = torch.where(row_active.unsqueeze(2), safe_neg_logits, torch.zeros_like(neg_logits))

        lse_neg = torch.logsumexp(safe_neg_logits, dim=-1)                                # [B, p]
        per_pos_loss = F.softplus(lse_neg - s) * row_active.float()                       # [B, p]

        if pos_weights is None:
            pos_cnt = is_pos.float().sum(dim=1).clamp_min(1.0)
            per_feed_loss = (per_pos_loss.sum(dim=1) / pos_cnt) * active_feed.float()
        else:
            pw = pos_weights.float().clamp_min(0.0) * row_active.float()
            pw_sum = pw.sum(dim=1)
            has_pw = active_feed & (pw_sum > 0.0)
            if not bool(has_pw.any()):
                return (s * 0.0).sum()
            per_feed_loss = ((per_pos_loss * pw).sum(dim=1) / pw_sum.clamp_min(1e-6)) * has_pw.float()
            return per_feed_loss.sum() / has_pw.float().sum().clamp_min(1.0)

        return per_feed_loss.sum() / active_feed.float().sum().clamp_min(1.0)
