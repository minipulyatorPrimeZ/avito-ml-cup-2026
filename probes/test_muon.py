"""23.11: проверки MuonAdamW / WSD из D:\\avitoTech\\tmp\\nn_rank_muon.py до GPU."""
import copy
import importlib.util
import sys

import torch
from torch import nn

sys.path.insert(0, r"D:\avitoTech\competition")
spec = importlib.util.spec_from_file_location("nr", r"D:\avitoTech\tmp\nn_rank_muon.py")
nr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nr)

torch.manual_seed(0)
# 1) Ньютон–Шульц: сингулярные числа результата ~ [0.7, 1.2]
for shape in [(64, 64), (128, 384), (384, 128), (3, 200)]:
    G = torch.randn(*shape)
    sv = torch.linalg.svdvals(nr._ns_orth(G))
    print("NS", shape, f"sv min {sv.min():.3f} median {sv.median():.3f} max {sv.max():.3f}")
    assert sv.max() < 1.3 and sv.median() > 0.6, sv

# 2) игрушечная модель: loss падает; сохранение / загрузка состояния -> тот же следующий шаг
model = nn.Sequential(nn.Embedding(10, 16), nn.Flatten(), nn.Linear(16 * 4, 32), nn.ReLU(), nn.Linear(32, 1))
mha = nn.MultiheadAttention(16, 4, batch_first=True)
full = nn.ModuleDict({"m": model, "a": mha})
gs, (nmu, nad) = nr.muon_groups(full, 0.02)
print("группы:", [(g["kind"], g["split3"] if g["kind"] == "muon" else "-", sum(p.numel() for p in g["params"])) for g in gs], nmu, nad)
assert any(g.get("split3") for g in gs)
opt = nr.MuonAdamW(gs, lr=2e-3)
x = torch.randint(0, 10, (256, 4))
y = (x.sum(1, keepdim=True).float() / 20.0)


def loss_fn():
    h = full["m"][0](x)
    a, _ = full["a"](h, h, h)
    z = full["m"][1:](a)
    return ((z - y) ** 2).mean()


l0 = loss_fn().item()
for i in range(200):
    opt.zero_grad()
    loss = loss_fn()
    loss.backward()
    opt.step()
l1 = loss_fn().item()
print(f"loss {l0:.4f} -> {l1:.4f}")
assert l1 < 0.5 * l0
sd = copy.deepcopy(opt.state_dict())
full2 = copy.deepcopy(full)
gs2, _ = nr.muon_groups(full2, 0.02)
opt2 = nr.MuonAdamW(gs2, lr=2e-3)
opt2.load_state_dict(sd)
opt.zero_grad(); loss_fn().backward(); opt.step()
x_save = full
full = full2
opt2.zero_grad(); loss_fn().backward(); opt2.step()
d = max((p1 - p2).abs().max().item() for p1, p2 in zip(x_save.parameters(), full2.parameters()))
print("разница после шага из загруженного состояния:", d)
assert d < 1e-6

# 3) LambdaLR поверх MuonAdamW масштабирует lr всех групп
sch = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 0.5)
print("lr групп после LambdaLR:", [g["lr"] for g in opt2.param_groups])
assert all(abs(g["lr"] - 1e-3) < 1e-12 for g in opt2.param_groups)

# 4) разбиение настоящей модели (pair и трансформер, d128)
for arch, kw in (("pair", dict(arch="pair", pair_topk=8, pair_last=4, pair_cv=True)), ("trans", {})):
    cfg = dict(d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, aux_pos=1.0, istat=True, covis=True, hist_norm=True, item_mlp=True, lead=True, **kw)
    m = nr.build_model(cfg)
    gs, (nmu, nad) = nr.muon_groups(m, 0.02)
    print(arch, "Muon", nmu, "AdamW", nad, "| групп", len(gs), "| in_proj (split3):", sum(len(g["params"]) for g in gs if g.get("split3")))
print("ВСЕ ПРОВЕРКИ ПРОШЛИ")
