import fb, numpy as np, torch
import torch.nn.functional as F
nr = fb.nr
from common import parts
model, cfg, _ = fb.load_model("nn_pair12_s36")
E = fb.setup(cfg)
blk = nr.Block(parts(fb.DATA, "val")[0], E, 256)
def sel(b):
    tb = nr.to_dev(b, torch.device("cpu"))
    cn = F.normalize(tb["c_emb"].float(), dim=-1); hn = F.normalize(tb["h_emb"].float(), dim=-1)
    S = torch.einsum("bmd,bhd->bmh", cn, hn)
    cvp = tb["pair_cv"].float(); hm = tb["h_mask"][:, None, :]
    ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone()
    ks[:, :, :4] = -3.0
    top = ks.topk(8, -1)
    return S[0], ks[0], top.indices[0], top.values[0], tb["h_mask"][0], tb
f, g = 37, None
order = np.argsort(blk.ncand, kind="stable"); hl = np.diff(blk.hoff)
j = np.flatnonzero(order == f)[0]
g = [x for x in order[max(0, j-5): j+6] if x != f and hl[x] > hl[f] and blk.ncand[x] == blk.ncand[f]][0]
S1, k1, i1, v1, m1, t1 = sel(blk.make(np.array([f])))
S2, k2, i2, v2, m2, t2 = sel(blk.make(np.array([f, g])))
H1 = S1.shape[1]
print("H", H1, S2.shape[1], "max|S1-S2|", (S1 - S2[:, :H1]).abs().max().item(), "маски равны", bool((m1 == m2[:H1]).all()), "после H1 маска:", int(m2[H1:].sum()))
print("pair_cv равны:", bool((t1["pair_cv"][0] == t2["pair_cv"][0][:, :H1]).all()), "ненулевых", int((t1["pair_cv"][0] > 0).sum()))
for c in range(3):
    print("канд", c, "idx1", sorted(i1[c].tolist()), "idx2", sorted(i2[c].tolist()))
    print("   val1", np.round(np.sort(v1[c].numpy())[::-1], 4), "\n   val2", np.round(np.sort(v2[c].numpy())[::-1], 4))
he = blk.hemb[blk.hoff[f]:blk.hoff[f+1]]
print("уникальных эмбеддингов в истории", len(np.unique(he[he >= 0])), "из", (he >= 0).sum())
