"""26.11: pair + --xcols (без hz) — прямой проход и шаг обучения на CPU (настоящий батч val): конечность, градиенты, вклад обхода при старте 0."""
import sys

import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as m

DATA = r"D:\avitoTech\competition\competition"
base = dict(d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, aux_pos=1.0, istat=True, covis=True, hist_norm=True, item_mlp=True,
            fp32_sim=True, arch="pair", pair_cv=True, pair_topk=8, pair_last=4)
m.need_pop(base, DATA, ["val"])
E = m.load_embeddings(DATA, "val", True)
files = sorted((m.Path(DATA) / "val" / "impressions").glob("*.parquet"))[:1]
b = next(iter(m.batch_stream(files, E, 256, 3000, 256, False, 0)))
tb = m.to_dev(b, torch.device("cpu"))
cm = tb["c_mask"]
outs = []
for xc in (False, True):
    torch.manual_seed(0)
    model = m.build_model(dict(base, xcols=xc))
    model.eval()
    with torch.no_grad():
        outs.append(model(tb))
    print("xcols", xc, "параметров", sum(p.numel() for p in model.parameters()))
r0, r1 = outs
assert torch.isfinite(r1[cm]).all()
print("разница скоров при старте (обход с нуля, но вход шире — ожидаем ≠ 0 из-за первой линейной):", (r0 - r1)[cm].abs().max().item())
model.train()
rel = model(tb)
loss = -(torch.log_softmax(rel.float().masked_fill(~cm, -1e4), 1) * tb["c_y"].float()).sum() / cm.shape[0] if "c_y" in tb else rel[cm].pow(2).mean()
loss.backward()
bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
nog = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
print("loss", float(loss), "нечисловые градиенты", bad, "без градиента", nog)
assert not bad
print("PAIR + XCOLS OK")
