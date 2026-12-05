import fb, numpy as np, torch
nr = fb.nr
from common import parts
model, cfg, _ = fb.load_model("nn_pair12_s36")
E = fb.setup(cfg)
blk = nr.Block(parts(fb.DATA, "val")[0], E, 256)
caps = {}
model.pair_g.register_forward_hook(lambda m, i, o: caps.__setitem__("g", (i[0].detach().clone(), o.detach().clone())))
model.pair_out.register_forward_hook(lambda m, i, o: caps.__setitem__("o", (i[0].detach().clone(), o.detach().clone())))
f = 37
order = np.argsort(blk.ncand, kind="stable"); hl = np.diff(blk.hoff)
j = np.flatnonzero(order == f)[0]
g = [x for x in order[max(0, j-5): j+6] if x != f and hl[x] > hl[f] and blk.ncand[x] == blk.ncand[f]][0]
with torch.no_grad():
    model(nr.to_dev(blk.make(np.array([f])), torch.device("cpu"))); c1 = dict(caps)
    model(nr.to_dev(blk.make(np.array([f, g])), torch.device("cpu"))); c2 = dict(caps)
gi1, gi2 = c1["g"][0][0], c2["g"][0][0]      # [M, K, F]
print("вход pair_g формы", gi1.shape, gi2.shape)
d = (gi1 - gi2).abs()
print("разность входа pair_g по слотам (max по кандидатам и признакам):", d.amax((0, 2)).numpy().round(3))
print("по группам признаков: c", d[..., :48].max().item(), "h", d[..., 48:96].max().item(), "c*h", d[..., 96:144].max().item(), "ext", d[..., 144:].amax((0, 1)).numpy())
oi1, oi2 = c1["o"][0][0], c2["o"][0][0]
d = (oi1 - oi2).abs()
print("вход pair_out: cin", d[:, :128].max().item(), "u", d[:, 128:256].max().item(), "zs", d[:, 256:320].max().item(), "cnt", d[:, 320:].max().item())
