"""25.11: пакетный Muon == поматричный (CPU, fp32) на настоящей модели pair; время шага."""
import copy
import importlib.util
import sys
import time

import torch

sys.path.insert(0, r"D:\avitoTech\competition")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load(r"D:\avitoTech\tmp\nn_rank_backup_2311m.py", "old")  # не содержит Muon — берём эталон из установленной версии
cur = load(r"D:\avitoTech\competition\nn_rank.py", "cur")
new = load(r"D:\avitoTech\tmp\nn_rank_muonb.py", "new")
cfg = dict(d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, aux_pos=1.0, istat=True, covis=True, hist_norm=True, item_mlp=True, lead=True,
           arch="pair", pair_topk=8, pair_last=4, pair_cv=True)
torch.manual_seed(0)
m1 = cur.build_model(cfg)
m2 = copy.deepcopy(m1)
g1, _ = cur.muon_groups(m1, 0.02)
g2, _ = new.muon_groups(m2, 0.02)
o1 = cur.MuonAdamW(g1, lr=1e-3)
o2 = new.MuonAdamW(g2, lr=1e-3)
for it in range(3):
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        g = torch.randn_like(p1) * 0.01
        p1.grad = g.clone()
        p2.grad = g.clone()
    t = time.time(); o1.step(); t1 = time.time() - t
    t = time.time(); o2.step(); t2 = time.time() - t
    d = max((a - b).abs().max().item() for a, b in zip(m1.parameters(), m2.parameters()))
    print(f"шаг {it}: макс. разница весов {d:.2e}; время CPU поматрично {t1 * 1000:.0f} мс, пакетно {t2 * 1000:.0f} мс")
    assert d < 1e-5
print("ПАКЕТНЫЙ MUON СОВПАДАЕТ")
