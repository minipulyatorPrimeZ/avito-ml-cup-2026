# -*- coding: utf-8 -*-
"""21.11: проверка prod_loss_wcat (--aux-wcat) против расчёта в лоб циклом по лентам и группам."""
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/avitoTech/competition")
import nn_rank as N  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
B, M = 7, 23
mask = torch.zeros(B, M, dtype=torch.bool)
lens = [23, 5, 1, 12, 9, 2, 17]
for i, L in enumerate(lens):
    mask[i, :L] = True
cat = torch.from_numpy(rng.integers(0, 4, (B, M))).long()
cat[2, 0] = 9  # лента из одного кандидата
cat[5, :2] = torch.tensor([1, 2])  # лента без групп из >= 2
pos = torch.zeros(B, M, dtype=torch.long)
for i, L in enumerate(lens):
    pos[i, :L] = torch.from_numpy(rng.permutation(300)[:L])
prod = torch.randn(B, M, requires_grad=True)
w = torch.rand(B)
tau = 3.0


def naive(prod, w):
    tot, wsum = 0.0, 0.0
    for i in range(B):
        L = int(mask[i].sum())
        groups = {}
        for j in range(L):
            groups.setdefault(int(cat[i, j]), []).append(j)
        ces = []
        for g, mem in groups.items():
            if len(mem) < 2:
                continue
            ps = pos[i, mem].float()
            rk = ps.argsort().argsort().float()
            t = torch.softmax(-rk / tau, 0)
            lp = torch.log_softmax(prod[i, mem].float(), 0)
            ces.append(-(t * lp).sum())
        if not ces:
            continue
        tot = tot + w[i] * torch.stack(ces).mean()
        wsum += float(w[i])
    return tot / wsum


a = N.prod_loss_wcat(prod, pos, cat, mask, tau, w)
b = naive(prod, w)
print("vectorized", float(a), "naive", float(b))
assert abs(float(a) - float(b)) < 1e-5
ga = torch.autograd.grad(a, prod)[0]
gb = torch.autograd.grad(naive(prod, w), prod)[0]
assert torch.allclose(ga, gb, atol=1e-6), (ga - gb).abs().max()
assert float(ga[2].abs().sum()) == 0 and float(ga[5].abs().sum()) == 0 and float(ga[~mask].abs().sum()) == 0
a0 = N.prod_loss_wcat(prod, pos, cat, mask, tau, None)
print("без весов", float(a0), "градиент совпал, ленты без групп и паддинг без градиента: OK")
# под bf16-автокастом (как на GPU) — значение близко
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    a2 = N.prod_loss_wcat(prod.bfloat16(), pos, cat, mask, tau, w)
print("bf16 вход", float(a2), "разница", float(a2) - float(a))
print("ALL OK")
