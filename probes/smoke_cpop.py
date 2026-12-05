import sys, importlib.util, torch, numpy as np
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
spec = importlib.util.spec_from_file_location("nr", r"D:\avitoTech\tmp\nn_rank_new.py"); nr = importlib.util.module_from_spec(spec); spec.loader.exec_module(nr)
data = r"D:\avitoTech\competition\competition"
nr.load_cpop()
for split in ["val", "train"]:
    E = nr.load_embeddings(data, split, False) if split == "train" else nr.load_embeddings(data, split, True)
    blk = nr.Block(parts(data, split)[3], E, 256)
    feeds = blk.batches(3000, 32, False, None)[7]
    b = blk.make(feeds)
    cm = b["c_mask"]
    cp = b["c_cpop"][cm]
    print(split, "tables", np.unique(blk.cp_tbl)[:6], "self", blk.cp_self[:3], "ch>0", round(float(cp[:, 2].mean()), 3), "mean log1p ch", round(float(cp[:, 0].mean()), 3), "mean log1p cc", round(float(cp[:, 1].mean()), 3))
cfg = dict(d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, hmax=256, loss="listwise", xf=False, xf_mode="both", aux_pos=0.3,
           aux_next=0.0, istat=False, catf=False, bias_mlp=False, istat2=False, hf=False, fcat=False, idemb=False, cpop=True)
m = nr.build_model(cfg)
tb = nr.to_dev(b, torch.device("cpu"))
rel, prod = m(tb, both=True)
print("forward ok", tuple(rel.shape))
