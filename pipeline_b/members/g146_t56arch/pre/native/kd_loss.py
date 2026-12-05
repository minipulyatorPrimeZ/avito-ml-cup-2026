"""Masked, per-feed distillation losses for the student package."""
import math
from dataclasses import dataclass

import torch

from distill_runtime import soft_kl


@dataclass(frozen=True)
class KDConfig:
    tau: float = 2.0
    student_znorm: int = 0
    alpha: float = 0.5
    mode: str = 'kl'
    topk: int = 30

    def __post_init__(self):
        # The soft member uses FP32, including its temperature scale.
        tau_squared = self.tau * self.tau
        if (not math.isfinite(self.tau) or self.tau <= 0 or
                not 2.0**-149 <= tau_squared <= torch.finfo(torch.float32).max):
            raise ValueError('--kd-tau must be positive with a finite, nonzero FP32 square')
        if self.student_znorm not in (0, 1):
            raise ValueError('--kd-student-znorm must be 0 or 1')
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError('--kd-alpha must be in [0, 1]')
        if self.mode not in ('kl', 'dkd'):
            raise ValueError('--kd-mode must be kl or dkd')
        if not isinstance(self.topk, int) or self.topk < 2:
            raise ValueError('--kd-topk must be an integer >= 2')
        # Equivalent CLI and Python values have the same signed representation.
        object.__setattr__(self, 'tau', float(self.tau))
        object.__setattr__(self, 'alpha', float(self.alpha))
        object.__setattr__(self, 'student_znorm', int(self.student_znorm))


def feed_znorm(scores, mask):
    count = mask.sum(dim=1, keepdim=True)
    scores = scores.float().masked_fill(~mask, 0)
    mean = scores.sum(dim=1, keepdim=True) / count.clamp_min(1)
    centered = (scores - mean).masked_fill(~mask, 0)
    var = centered.square().sum(dim=1, keepdim=True) / (count - 1).clamp_min(1)
    return centered / (var + 1e-12).sqrt()


def group_logits(scaled, first, second):
    # Give empty groups a finite dummy reduction, then handle those feeds separately.
    groups = torch.stack((first, second), dim=1)
    values = scaled[:, None, :].masked_fill(~groups, -torch.inf)
    return values.masked_fill(~groups.any(dim=2, keepdim=True), 0).logsumexp(dim=2)


def masked_log_softmax(scaled, mask):
    # Empty feeds contribute zero, with zero gradient on every padded candidate.
    logits = scaled.masked_fill(~mask, -torch.inf).masked_fill(~mask.any(dim=1, keepdim=True), 0)
    return logits.log_softmax(dim=1).masked_fill(~mask, 0)


def masked_kl(student, teacher, mask):
    p = masked_log_softmax(student, mask)
    q = masked_log_softmax(teacher, mask)
    return (q.exp() * (q - p)).sum(dim=1).mean()


def ranking_dkd(scores, teacher, mask, tau, topk):
    """Binary head/tail KL plus teacher-conditioned KL within the head."""
    student, target = scores.float() / tau, teacher.float() / tau
    if topk >= mask.shape[1]:
        return masked_kl(student, target, mask)
    # Stable ties prefer the earlier candidate. Padding follows all finite logits.
    ranked = teacher.float().masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
    head = torch.zeros_like(mask).scatter_(1, ranked[:, :topk], True) & mask
    tail = mask & ~head
    sp = group_logits(student, head, tail).log_softmax(dim=1)
    tq = group_logits(target, head, tail).log_softmax(dim=1)
    binary = (tq.exp() * (tq - sp)).sum(dim=1).masked_fill(~tail.any(dim=1), 0)
    return binary.mean() + masked_kl(student, target, head)


def mixed_kd_loss(hard, scores, teacher, mask, config):
    if config.alpha == 0.0:
        return hard
    student = feed_znorm(scores, mask) if config.student_znorm else scores
    if config.mode == 'dkd':
        soft = ranking_dkd(student, teacher, mask, config.tau, config.topk)
    elif config.tau == 2.0 and not config.student_znorm:
        soft = soft_kl(student, teacher, mask, config.tau)
    else:
        soft = masked_kl(student.float() / config.tau, teacher.float() / config.tau, mask)
    return (1.0 - config.alpha) * hard + config.alpha * (config.tau * config.tau) * soft
