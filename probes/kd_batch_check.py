"""Проверка: поле tz в батче train, доля лент с целью, величина члена дистилляции у необученной сети и у учителя."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
n.load_teach(r"D:\avitoTech\tmp\teach_test")
cfg, sd, info = n.load_ckpt(n.Path(r"D:\avitoTech\competition\runs\far_f32"), "best")
n.need_pop(cfg, D, ["train"])
E = n.load_embeddings(D, "train", False)
f = parts(D, "train")[0]
blk = n.Block(f, E, 256)
sub = blk.day <= 8
bs = blk.batches(12000, 256, False, None, subset=sub)[:3]
teacher = n.build_model(cfg)
teacher.load_state_dict(sd)
teacher.eval()
torch.manual_seed(0)
fresh = n.build_model(cfg)
fresh.eval()
for feeds in bs:
    b = blk.make(feeds)
    tb = n.to_dev(b, torch.device("cpu"))
    m_ = tb["c_mask"]
    print("B", m_.shape, "tz_has", tb["tz_has"].float().mean().item(), "tz диапазон", float(tb["tz"][m_].min()), float(tb["tz"][m_].max()))
    tgt = torch.softmax((tb["tz"] * n.TEACH_A).masked_fill(~m_, -1e4), 1)
    ent = -(tgt * torch.log(tgt.clamp(min=1e-12))).sum(1).mean().item()
    with torch.no_grad():
        for nm, mdl in (("необученная", fresh), ("учитель s21", teacher)):
            rel, _ = mdl(tb, both=True)
            ld = -(tgt * F.log_softmax(rel.float().masked_fill(~m_, -1e4), 1)).sum(1).mean().item()
            print(f"  {nm:12s} CE к цели {ld:.4f} (энтропия цели {ent:.4f}, KL {ld - ent:.4f})")
