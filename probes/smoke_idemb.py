import sys, importlib.util, torch, numpy as np
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
spec = importlib.util.spec_from_file_location("nr", r"D:\avitoTech\tmp\nn_rank_new.py"); nr = importlib.util.module_from_spec(spec); spec.loader.exec_module(nr)
data = r"D:\avitoTech\competition\competition"
nr.load_idv()
E = nr.load_embeddings(data, "val", True)
blk = nr.Block(parts(data, "val")[0], E, 256)
feeds = blk.batches(3000, 32, False, None)[5]
b = blk.make(feeds)
cfg = dict(d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, hmax=256, loss="listwise", xf=False, xf_mode="both", aux_pos=0.3,
           aux_next=0.0, istat=False, catf=False, bias_mlp=False, istat2=False, hf=False, fcat=False, idemb=True, idemb_n=len(nr.IDV) + 1)
m = nr.build_model(cfg)
tb = nr.to_dev(b, torch.device("cpu"))
rel, prod = m(tb, both=True)
cm, hm = b["c_mask"], b["h_mask"]
print("rel", tuple(rel.shape), "candidates in vocab", round(float((b["c_idv"][cm] > 0).mean()), 3), "history in vocab", round(float((b["h_idv"][hm] > 0).mean()), 3))
(rel[tb["c_mask"]].sum() + prod[tb["c_mask"]].sum()).backward()
g = m.idemb.weight.grad
print("grad rows nonzero", int((g.abs().sum(1) > 0).sum()), "row0 grad", float(g[0].abs().sum()))
m0 = nr.build_model({**cfg, "idemb": False}); print("params with/without", sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m0.parameters()))
