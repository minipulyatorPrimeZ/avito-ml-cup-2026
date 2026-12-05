import sys
from pathlib import Path

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n
from common import parts

torch.set_num_threads(3)
DATA = Path(r"D:\avitoTech\competition\competition")
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair"}
n.set_ist_eval_window(2)
n.need_pop(cfg, DATA, ["train"])
m = n.build_model(cfg)
total = sum(p.numel() for p in m.parameters())
pair = sum(p.numel() for k, p in m.named_parameters() if k.startswith("pair_"))
print("параметров всего", total, "из них новых pair_*", pair, "| trans-части не используются:", sum(p.numel() for k, p in m.named_parameters() if k.startswith(("hist_enc", "dec."))))
E = n.load_embeddings(DATA, "train", False)
f = parts(DATA, "train")[0]
for b, fi in n.batch_stream([f], E, 256, 12000, 256, False, 0, with_file=True):
    tb = {k: (torch.as_tensor(v) if not isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    print("батч:", tb["c_mask"].shape, tb["h_mask"].shape)
    rel, prod = m(tb, both=True)
    logit = rel + m.bias(tb["pos"], tb)
    loss = n.loss_fn(logit, tb["target"], tb["c_mask"], "listwise") + 0.3 * n.prod_loss(prod, tb["pos"], tb["c_mask"], 10.0)
    loss.backward()
    miss = [k for k, p in m.named_parameters() if k.startswith("pair_") and p.grad is None]
    print("loss", float(loss), "конечен:", bool(torch.isfinite(loss)), "pair без градиента:", miss)
    print("rel: min/max", float(rel[tb["c_mask"]].min()), float(rel[tb["c_mask"]].max()))
    break
tr = n.build_model({**cfg, "arch": "trans"})
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
print("старая сеть грузится:", tr.load_state_dict(sd["state_dict"], strict=True))
