"""06.12 (рецензия Fable B, п. 5): косинус между градиентом вспомогательной потери псевдо-лент и градиентом потери клика на
НЕ виденных лентах (train, дни 11-13; модель far_hz_e6 учена на днях <= 8). По группам параметров; варианты целей (click / nonfeed / all)
и отрицательных (base = 24 своих некликнутых + 24 чужих позитива; hard = 24 своих + 24 ближайших по содержанию товара той же категории
из историй других лент батча). Опора — косинус градиента клика на двух половинах батчей (click-click).
  python grad_cos.py [--run far_hz_e6] [--batches 12]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\avitoTech\repo_new")
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="far_hz_e6")
ap.add_argument("--batches", type=int, default=12)
ap.add_argument("--tokens", type=int, default=12000)
a = ap.parse_args()
DATA = r"D:\avitoTech\competition\competition"
dev = torch.device("cpu")
torch.set_num_threads(6)
torch.manual_seed(0)

cfg, sd, info = n.load_ckpt(Path(r"D:\avitoTech\competition\runs") / a.run, "best")
model = n.build_model(cfg).to(dev)
model.load_state_dict(sd)
model.train()
for m in model.modules():                      # без dropout: сравниваем направления, не шум
    if isinstance(m, torch.nn.Dropout):
        m.p = 0.0
n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
n.need_pop(cfg, DATA, ["train"])
E = n.load_embeddings(DATA, "train", True)
files = [f for i, f in enumerate(parts(DATA, "train")) if i % 37 == 5][:8]
params = [(nm, p) for nm, p in model.named_parameters() if p.requires_grad]


def group(nm):
    for k in ("hz_enc", "hz_hn", "hz_mn"):
        if nm.startswith(k):
            return "история"
    if nm.startswith("item") or nm.startswith("cat."):
        return "товар"
    if nm.startswith("hz_cross") or nm.startswith("hz_self") or nm.startswith("hz_cn") or nm.startswith("hz_ret"):
        return "кандидат×история"
    if nm.startswith("head") or nm.startswith("lin_by") or nm.startswith("norm"):
        return "голова"
    return "прочее"


def grads(loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {nm: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for nm, p in params}


def hard_negs(pb, tb, rows_src, k=24):
    """Заменить «чужих позитивов» на k ближайших по содержанию событий той же категории из историй других лент батча."""
    he, hm, hc = tb["h_emb"], tb["h_mask"], tb["h_cat"]
    B, H, D = he.shape
    pool_e = he.reshape(B * H, D).float()
    pool_c = hc.reshape(B * H)
    pool_r = torch.arange(B).repeat_interleave(H)
    ok = hm.reshape(B * H)
    pe = pb["c_emb"][:, 0].float()
    pc = pb["c_cat"][:, 0]
    A = pe.shape[0]
    cs = F.normalize(pe, dim=-1) @ F.normalize(pool_e, dim=-1).T                    # [A, B*H]
    bad = (~ok)[None, :] | (pool_c[None, :] != pc[:, None]) | (pool_r[None, :] == rows_src[:, None]) | (cs > 0.999)
    cs = cs.masked_fill(bad, -9.0)
    v, ix = cs.topk(k, 1)
    good = v > -8.0
    n_own = pb["c_emb"].shape[1] - 1 - k
    ce = pb["c_emb"].clone()
    cc = pb["c_cat"].clone()
    cm = pb["c_mask"].clone()
    ce[:, 1 + n_own:] = pool_e[ix].to(ce.dtype)
    cc[:, 1 + n_own:] = pool_c[ix]
    cm[:, 1 + n_own:] = good
    out = dict(pb)
    out.update(c_emb=ce, c_cat=cc, c_mask=cm)
    return out


def pseudo_rows(tb, anchor):
    """make_pseudo + номера исходных строк (те же правила отбора, что внутри make_pseudo)."""
    torch.manual_seed(1)
    pb = n.make_pseudo(tb, 24, 24, anchor)
    hm, het, hsrc = tb["h_mask"], tb["h_et"], tb["h_src"]
    older = hm.flip(1).long().cumsum(1).flip(1) - hm.long()
    fc = (het == 1) & (hsrc == 1)
    kind = fc if anchor == "click" else (~fc if anchor == "nonfeed" else torch.ones_like(hm))
    rows = (hm & kind & (older >= 5)).any(1).nonzero().squeeze(1)
    return pb, rows


def pseudo_loss(pb):
    rel = model(pb).float().masked_fill(~pb["c_mask"], -1e4)
    return -F.log_softmax(rel, 1)[:, 0].mean(), (rel.argmax(1) == 0).float().mean().item()


VAR = [("click", "base"), ("nonfeed", "base"), ("all", "base"), ("click", "hard"), ("nonfeed", "hard")]
acc = {"click_A": None, "click_B": None}
for v in VAR:
    acc[v] = None
top1 = {v: [] for v in VAR}


def add(key, g):
    acc[key] = g if acc[key] is None else {k: acc[key][k] + g[k] for k in g}


nb = 0
for b in n.batch_stream(files, E, cfg["hmax"], a.tokens, 256, True, 0, day_min=11):
    tb = n.to_dev(b, dev)
    y = tb["target"].float()
    keep = (y * tb["c_mask"].float()).sum(1) > 0
    if keep.sum() < 8:
        continue
    rel = model(tb).float().masked_fill(~tb["c_mask"], -1e4)
    lp = F.log_softmax(rel, 1)
    yy = y * tb["c_mask"].float()
    lc = -((lp * yy).sum(1) / yy.sum(1).clamp(min=1))[keep].mean()
    add("click_A" if nb % 2 == 0 else "click_B", grads(lc))
    for anc, neg in VAR:
        pb, rows = pseudo_rows(tb, anc)
        if pb is None:
            continue
        if neg == "hard":
            pb = hard_negs(pb, tb, rows)
        lh, t1 = pseudo_loss(pb)
        top1[(anc, neg)].append(t1)
        add((anc, neg), grads(lh))
    nb += 1
    print(f"батч {nb}", flush=True)
    if nb >= a.batches:
        break

groups = sorted({group(nm) for nm, _ in params})


def cos(g1, g2, grp=None):
    num = d1 = d2 = 0.0
    for nm, _ in params:
        if grp is not None and group(nm) != grp:
            continue
        x, z = g1[nm].flatten().double(), g2[nm].flatten().double()
        num += float(x @ z)
        d1 += float(x @ x)
        d2 += float(z @ z)
    return num / max(np.sqrt(d1 * d2), 1e-30)


gc = {k: acc["click_A"][k] + acc["click_B"][k] for k in acc["click_A"]}
print(f"\nмодель {a.run} ({info}); батчей {nb}; ленты train дней 11-13 (не виденные)")
print("опора click_A × click_B: все %+.3f | " % cos(acc["click_A"], acc["click_B"]) + " | ".join(f"{g} {cos(acc['click_A'], acc['click_B'], g):+.3f}" for g in groups))
for v in VAR:
    if acc[v] is None:
        continue
    print(f"{v[0]:>8}/{v[1]:<4} top1 {np.mean(top1[v]):.3f}  cos с кликом: все {cos(acc[v], gc):+.3f} | "
          + " | ".join(f"{g} {cos(acc[v], gc, g):+.3f}" for g in groups))
