import sys, importlib.util, torch, numpy as np, json
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
spec = importlib.util.spec_from_file_location("nr", r"D:\avitoTech\tmp\nn_rank_new.py"); nr = importlib.util.module_from_spec(spec); spec.loader.exec_module(nr)
data = r"D:\avitoTech\competition\competition"
nr.load_dw()
E = nr.load_embeddings(data, "train", False)
blk = nr.Block(parts(data, "train")[5], E, 256)
print("train block dw: mean", round(float(blk.dw.mean()), 3), "min", round(float(blk.dw.min()), 2), "max", round(float(blk.dw.max()), 2))
b = blk.make(blk.batches(3000, 32, False, None)[4])
print("batch dw", np.round(b["dw"][:6], 2))
Ev = nr.load_embeddings(data, "val", True)
bv = nr.Block(parts(data, "val")[0], Ev, 256)
print("val block dw:", bv.dw)
cfg = json.load(open(r"runs\nn_aux_e8\config.json"))
m = nr.build_model(cfg); m.load_state_dict(torch.load(r"runs\nn_aux_e8\model.pt", map_location="cpu", weights_only=False)["state_dict"])
print("old checkpoint loads: ok")
