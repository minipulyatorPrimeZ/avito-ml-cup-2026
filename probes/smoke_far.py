import sys
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np
import nn_rank as N
from common import parts, find_root
data = find_root(r"D:\avitoTech\competition\competition")
N.load_istat()
E_va = N.load_embeddings(data, "val", True)
vf = parts(data, "val")[0]
res = {}
for w in (3, 2):
    N.set_ist_eval_window(w)
    blk = N.Block(vf, E_va, 256)
    assert (blk.ist_v == w).all()
    b = blk.make(np.arange(20))
    res[w] = b["c_ist"][b["c_mask"]]
print("window 3 vs 2: mean log1p(n_item)", res[3][:, 0].mean().round(4), res[2][:, 0].mean().round(4),
      "| item seen share", res[3][:, 3].mean().round(3), res[2][:, 3].mean().round(3))
# day filter on a train file (make() replaced by a stub: only days of the batch)
N.Block.make = lambda self, feeds: {"days": self.day[feeds]}
tf = parts(data, "train")[0]
days_all = np.concatenate([b["days"] for b in N.batch_stream([tf], None, 256, 12000, 256, False, 0)])
days_far = np.concatenate([b["days"] for b in N.batch_stream([tf], None, 256, 12000, 256, False, 0, day_max=8)])
print("train file feeds:", len(days_all), "-> day<=8:", len(days_far), f"({len(days_far)/len(days_all):.3f}); max day kept", days_far.max(),
      "| days present", np.unique(days_all).tolist())
