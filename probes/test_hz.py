"""25.11: проверки --arch hz и --xcols на CPU (настоящий батч val): конечность, независимость от соседей по батчу и паддинга,
доп. столбцы против расчёта в лоб, нулевой вклад поиска при старте, градиенты, группы Muon, время шага."""
import importlib.util
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
spec = importlib.util.spec_from_file_location("m", r"D:\avitoTech\tmp\nn_rank_hz.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

DATA = r"D:\avitoTech\competition\competition"
cfg = dict(d=192, layers=2, hist_layers=1, heads=4, dropout=0.1, aux_pos=1.0, istat=True, covis=True, hist_norm=True, item_mlp=True,
           lead=True, lead_dir=r"D:\avitoTech\feats\lead_rnd", fp32_sim=True, arch="hz", pair_cv=True, xcols=True, act="gelu")
m.need_pop(cfg, DATA, ["val"])
E = m.load_embeddings(DATA, "val", True)
files = sorted((m.Path(DATA) / "val" / "impressions").glob("*.parquet"))[:1]
b = next(iter(m.batch_stream(files, E, 256, 3000, 256, False, 0)))
dev = torch.device("cpu")
tb = m.to_dev(b, dev)
B, M = tb["c_mask"].shape
H = tb["h_mask"].shape[1]
print("батч", B, "лент, M", M, "H", H, "ключи", sorted(tb.keys()))

torch.manual_seed(0)
model = m.build_model(cfg)
model.eval()
with torch.no_grad():
    rel = model(tb)
assert torch.isfinite(rel[tb["c_mask"]]).all()
print("1. конечно")

# 2. одна лента отдельно, без паддинга
nc = tb["c_mask"].sum(1)
nh = tb["h_mask"].sum(1)
hl = torch.tensor([int(r.nonzero().max()) + 1 if r.any() else 1 for r in tb["h_mask"]])   # до последнего события с эмбеддингом (маска не префикс)
cl = torch.tensor([int(r.nonzero().max()) + 1 for r in tb["c_mask"]])
assert (cl == nc).all()


def one(i):
    out = {}
    for k, v in tb.items():
        if not torch.is_tensor(v) or v.ndim == 0 or v.shape[0] != B:
            out[k] = v
            continue
        x = v[i:i + 1]
        for dim in range(1, x.ndim):
            if x.shape[dim] == M and M != H:
                x = x.narrow(dim, 0, int(nc[i]))
            elif x.shape[dim] == H and M != H and int(hl[i]) >= 20:   # sims (top5, max20) у коротких историй зависят от паддинга — старое свойство
                x = x.narrow(dim, 0, int(hl[i]))
        out[k] = x
    return out


assert M != H
worst = 0.0
for i in range(min(B, 6)):
    with torch.no_grad():
        r1 = model(one(i))[0]
    d = (r1 - rel[i, :int(nc[i])]).abs().max().item()
    worst = max(worst, d)
print(f"2. лента отдельно против батча: макс. разница {worst:.2e}")
assert worst < 1e-4

# 3. доп. столбцы против расчёта в лоб (лента 0)
S = torch.einsum("bmd,bhd->bmh", torch.nn.functional.normalize(tb["c_emb"].float(), dim=-1), torch.nn.functional.normalize(tb["h_emb"].float(), dim=-1))
cn = torch.nn.functional.normalize(tb["c_emb"].float(), dim=-1)
hn = torch.nn.functional.normalize(tb["h_emb"].float(), dim=-1)
un = torch.nn.functional.normalize(tb["user"].float(), dim=-1)
sim = m.Ranker.sims(cn, un, hn, tb["h_mask"])
n_c = tb["c_mask"].sum(1, keepdim=True).float()
xc = m.hz_xcols(tb, S, sim, tb["c_mask"], tb["h_mask"], n_c, tb["h_mask"].sum(1, keepdim=True).float())
assert xc.shape[-1] == m.NXC, xc.shape
i = 0
n, h = int(nc[i]), int(nh[i])
f = tb["c_f"][i, :n].float().numpy()
cat = tb["c_cat"][i, :n].numpy()
hv = tb["h_mask"][i].numpy()
hpos = np.nonzero(hv)[0]                       # позиции событий с эмбеддингом (маска не префикс)
hcat = tb["h_cat"][i].numpy()[hv]
het = tb["h_et"][i].numpy()[hv]
Si = S[i, :n].numpy()[:, hv]
err = 0.0
for j in range(n):
    zf = (f[j] - f.mean(0)) / (f.std(0) + 1e-3)
    err = max(err, np.abs(np.clip(zf, -5, 5) - xc[i, j, :5].numpy()).max())
    pc = ((f[j] > f).sum(0) + 0.5 * (f[j] == f).sum(0) - 0.5) / max(n - 1, 1)
    err = max(err, np.abs(pc - xc[i, j, 11:16].numpy()).max())
    for t in range(1, 11):
        sel = het == t
        v = Si[j, sel].max() if sel.any() else -1.0
        err = max(err, abs(v - xc[i, j, 16 + t - 1].item()))
    same = hcat == cat[j]
    err = max(err, abs(math.log1p(same.sum()) - xc[i, j, 26].item()), abs(same.sum() / max(h, 1) - xc[i, j, 27].item()))
    for t in range(1, 11):
        err = max(err, abs(math.log1p((same & (het == t)).sum()) - xc[i, j, 28 + t - 1].item()))
    first = hpos[np.argmax(same)] if same.any() else 256
    err = max(err, abs(math.log1p(first) / math.log(257) - xc[i, j, 38].item()), abs(float(same.any()) - xc[i, j, 39].item()))
    err = max(err, abs((cat == cat[j]).sum() / n - xc[i, j, 40].item()))
print(f"3. доп. столбцы против расчёта в лоб: макс. ошибка {err:.2e}")
assert err < 1e-4

# 4. поиск с нулевым выходом не меняет скор при старте
ret = model.hz_ret
model.hz_ret = None
with torch.no_grad():
    rel0 = model(tb)
model.hz_ret = ret
d0 = (rel0 - rel)[tb["c_mask"]].abs().max().item()
print(f"4. поиск при старте: разница {d0:.2e}")
assert d0 < 1e-5

# 5. градиенты, Muon, время
model.train()
gs, (nmu, nad) = m.muon_groups(model, 0.02)
opt = m.MuonAdamW(gs, lr=1e-3)
print(f"5. параметров: всего {sum(p.numel() for p in model.parameters()) / 1e6:.2f} млн, Muon {nmu / 1e6:.2f} млн, AdamW {nad / 1e6:.3f} млн")
for it in range(3):
    t = time.time()
    rel, prod = model(tb, both=True)
    y = tb["target"].float() * tb["c_mask"].float()
    lp = torch.log_softmax(rel.masked_fill(~tb["c_mask"], -1e4), 1)
    loss = -(lp * y).sum() / y.sum().clamp(min=1) + prod[tb["c_mask"]].pow(2).mean() * 0.01
    opt.zero_grad()
    loss.backward()
    bad = [n_ for n_, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, bad
    opt.step()
    print(f"   шаг {it}: loss {loss.item():.4f}, {time.time() - t:.2f} с")
g_out = model.hz_ret.out.weight.grad
nog = [n_ for n_, p in model.named_parameters() if p.grad is None]
print("   без градиента:", nog)
assert g_out is not None and g_out.abs().sum() > 0
print("   после шагов: |W выхода поиска|", f"{model.hz_ret.out.weight.abs().mean().item():.2e}", "приор", model.hz_prior.data.numpy().round(3))
print("ВСЕ ПРОВЕРКИ HZ ПРОЙДЕНЫ")
