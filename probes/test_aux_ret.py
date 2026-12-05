"""20.11: проверки --aux-ret до GPU.
(1) ret_loss_fn против расчёта в лоб на случайных данных (с повторами товаров между лентами, пустыми категориями).
(2) старые режимы: модель без ret из нового nn_rank.py даёт те же скоры, что из резервной копии (одинаковые веса, один батч).
(3) модель с --aux-ret --ret-feat: прямой проход, потеря конечна, градиенты доходят до башен отборщика и до item-башни."""
import importlib.util
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\avitoTech\competition")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


new = load("nn_new", r"D:\avitoTech\competition\nn_rank.py")
old = load("nn_old", r"D:\avitoTech\tmp\nn_rank_backup_2011.py")

# ---------- (1) потеря против расчёта в лоб
torch.manual_seed(0)
B, M, d = 7, 9, 16
c_mask = torch.rand(B, M) < 0.8
c_mask[:, 0] = True
c_cat = torch.randint(0, 3, (B, M))
c_iid = torch.randint(0, 25, (B, M))      # много повторов между лентами
u = F.normalize(torch.randn(B, d), dim=-1)
v = F.normalize(torch.randn(B, M, d), dim=-1)
scale = torch.tensor(7.0)
for neg in ["cat", "all"]:
    got, okm = new.ret_loss_fn((u, v, scale), c_mask, c_cat, c_iid, neg)
    per_feed = []
    nok = 0
    ntot = 0
    for f in range(B):
        own = set(c_iid[f][c_mask[f]].tolist())
        ls = []
        for i in range(M):
            if not c_mask[f, i]:
                continue
            ntot += 1
            sp = float(scale * (u[f] @ v[f, i]))
            negs = []
            for g in range(B):
                for j in range(M):
                    if not c_mask[g, j] or g == f or int(c_iid[g, j]) in own:
                        continue
                    if neg == "cat" and int(c_cat[g, j]) != int(c_cat[f, i]):
                        continue
                    negs.append(float(scale * (u[f] @ v[g, j])))
            if not negs:
                continue
            nok += 1
            lse = math.log(sum(math.exp(x) for x in negs))
            ls.append(math.log1p(math.exp(lse - sp)))
        if ls:
            per_feed.append(sum(ls) / len(ls))
    ref = sum(per_feed) / len(per_feed)
    print(f"(1) neg={neg}: ret_loss_fn {float(got):.6f}  в лоб {ref:.6f}  доля с негативами {float(okm):.3f} / {nok / ntot:.3f}")
    assert abs(float(got) - ref) < 1e-4 and abs(float(okm) - nok / ntot) < 1e-6

# ---------- общий синтетический батч
def batch(B=5, M=11, H=13, seed=1):
    g = torch.Generator().manual_seed(seed)
    b = {}
    b["c_mask"] = torch.rand(B, M, generator=g) < 0.85
    b["c_mask"][:, 0] = True
    b["c_emb"] = torch.randint(-100, 100, (B, M, 128), generator=g).to(torch.int8)
    b["c_missing"] = torch.zeros(B, M)
    b["c_cat"] = torch.randint(128, 140, (B, M), generator=g)
    b["c_f"] = torch.rand(B, M, 5, generator=g)
    b["h_mask"] = torch.rand(B, H, generator=g) < 0.7
    b["h_mask"][0] = False                                          # пользователь без истории
    b["h_emb"] = torch.randint(-100, 100, (B, H, 128), generator=g).to(torch.int8)
    b["h_cat"] = torch.randint(128, 140, (B, H), generator=g)
    b["h_et"] = torch.randint(0, 5, (B, H), generator=g)
    b["h_src"] = torch.randint(0, 5, (B, H), generator=g)
    b["user"] = torch.randint(-100, 100, (B, 128), generator=g).to(torch.int8)
    b["c_iid"] = torch.randint(0, 30, (B, M), generator=g)
    b["target"] = (torch.rand(B, M, generator=g) < 0.1) & b["c_mask"]
    b["pos"] = torch.arange(M)[None, :].expand(B, M).contiguous()
    return b


# ---------- (2) старые режимы без изменений
for arch in ["pair", "trans"]:
    cfg = {"d": 32, "layers": 1, "hist_layers": 1, "heads": 4, "dropout": 0.0, "aux_pos": 1.0, "arch": arch, "item_mlp": True,
           "hist_norm": True, "pair_topk": 4 if arch == "pair" else 0, "pair_last": 2 if arch == "pair" else 0}
    torch.manual_seed(5)
    mo = old.build_model(cfg).eval()
    mn = new.build_model(cfg).eval()
    mn.load_state_dict(mo.state_dict())
    b = batch()
    with torch.no_grad():
        ro, po = mo(b, both=True)
        rn, pn = mn(b, both=True)
    dr = float((ro - rn).abs().max())
    dp = float((po - pn).abs().max())
    print(f"(2) {arch}: старый против нового без ret — max|Δrel| {dr:.2e}, max|Δprod| {dp:.2e}")
    assert dr == 0.0 and dp == 0.0

# ---------- (3) с отборщиком
for arch in ["pair", "trans"]:
    cfg = {"d": 32, "layers": 1, "hist_layers": 1, "heads": 4, "dropout": 0.0, "aux_pos": 1.0, "arch": arch, "item_mlp": True,
           "hist_norm": True, "pair_topk": 4 if arch == "pair" else 0, "pair_last": 2 if arch == "pair" else 0,
           "aux_ret": 0.5, "ret_feat": True}
    torch.manual_seed(5)
    m = new.build_model(cfg).train()
    b = batch()
    rel, prod = m(b, both=True)
    assert m.ret_out is not None
    lr_, okr = new.ret_loss_fn(m.ret_out, b["c_mask"], b["c_cat"], b["c_iid"], "cat")
    loss = F.cross_entropy(rel.masked_fill(~b["c_mask"], -1e4), b["target"].float().argmax(1)) + 0.5 * lr_
    loss.backward()
    gq = float(m.ret_q.grad.abs().sum())
    gv = float(m.ret_v[0].weight.grad.abs().sum())
    gi = float(m.item.lin.weight.grad.abs().sum())
    gs = float(m.ret_scale.grad.abs())
    print(f"(3) {arch}: потеря отбора {float(lr_):.4f} (с негативами {float(okr):.2f}); |grad| ret_q {gq:.3e}, ret_v {gv:.3e}, item {gi:.3e}, scale {gs:.3e}; rel конечен {bool(torch.isfinite(rel[b['c_mask']]).all())}")
    assert math.isfinite(float(lr_)) and gq > 0 and gv > 0 and gi > 0
    m.eval()
    with torch.no_grad():
        r2 = m(b)
    assert m.ret_out is None and torch.isfinite(r2[b["c_mask"]]).all()
    # отбор без признака (только вспомогательная цель) и признак без цели
    for ra, rf in [(0.5, False), (0.0, True)]:
        cfg2 = dict(cfg, aux_ret=ra, ret_feat=rf)
        m2 = new.build_model(cfg2).train()
        m2(b, both=True)
        print(f"    aux_ret={ra} ret_feat={rf}: ret_out {'есть' if m2.ret_out is not None else 'нет'}")
print("все проверки пройдены")
