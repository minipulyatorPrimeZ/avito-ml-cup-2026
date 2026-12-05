import fb, numpy as np, torch
nr = fb.nr
from common import parts
model, cfg, _ = fb.load_model("nn_pair12_s36")
E = fb.setup(cfg)
blk = nr.Block(parts(fb.DATA, "val")[0], E, 256)
hl = np.diff(blk.hoff)
valid = np.array([ (blk.hemb[blk.hoff[i]:blk.hoff[i+1]] >= 0).sum() for i in range(blk.n)])
order = np.argsort(blk.ncand, kind="stable")
# лента с историей 30..150 и её сосед по длине ленты с полной историей
cands = [f for f in order if 30 <= hl[f] <= 150]
caps = {}
def hook(name):
    def h(mod, inp, out):
        caps[name] = out.detach().clone()
    return h
model.pair_g.register_forward_hook(hook("pair_g")); model.pair_out.register_forward_hook(hook("pair_out")); model.pair_ctx.register_forward_hook(hook("pair_ctx")); model.cnum.register_forward_hook(hook("cnum"))
done = 0
for f in cands[:400]:
    j = np.flatnonzero(order == f)[0]
    nb = [g for g in order[max(0, j-5): j+6] if g != f and hl[g] > hl[f] and blk.ncand[g] == blk.ncand[f]]
    if not nb: continue
    g = nb[0]
    with torch.no_grad():
        b1 = blk.make(np.array([f])); r1 = model(nr.to_dev(b1, torch.device("cpu"))); c1 = dict(caps)
        b2 = blk.make(np.array([f, g])); r2 = model(nr.to_dev(b2, torch.device("cpu"))); c2 = dict(caps)
    d = (r1[0] - r2[0]).abs().max().item()
    print(f"лента {f}: ncand {blk.ncand[f]}, история {hl[f]} (валидных {valid[f]}), сосед история {hl[g]}; max|разность скоров| {d:.2e}")
    for k in c1:
        a, b_ = c1[k][0], c2[k][0]
        if a.shape == b_.shape:
            print(f"   {k}: max|разность| {(a - b_).abs().max().item():.2e}")
        else:
            print(f"   {k}: формы {tuple(a.shape)} и {tuple(b_.shape)}")
    done += 1
    if done >= 4: break
