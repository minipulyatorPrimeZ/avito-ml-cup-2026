import sys
from pathlib import Path
sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch
import nn_rank as n
from common import parts
torch.set_num_threads(2)
DATA = Path(r"D:\avitoTech\competition\competition")
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "hybrid", "pair_topk": 16, "pair_last": 8, "pair_cv": True}
n.set_ist_eval_window(2); n.need_pop(cfg, DATA, ["train"])
E = n.load_embeddings(DATA, "train", False)
m = n.build_model(cfg)
for k, (b, fi) in enumerate(n.batch_stream([parts(DATA, "train")[7]], E, 256, 3000, 64, False, 0, with_file=True)):
    if k < 2: continue
    tb = {kk: torch.as_tensor(v) for kk, v in b.items() if kk not in ("feed_id", "item_id")}
    rel, prod = m(tb, both=True)
    loss = n.loss_fn(rel + m.bias(tb["pos"], tb), tb["target"], tb["c_mask"], "listwise")
    loss.backward()
    print("гибрид на реальном батче:", tb["c_mask"].shape, "loss", float(loss), "без градиента:", [kk for kk, q in m.named_parameters() if q.grad is None][:6])
    break
