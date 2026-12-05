import os

p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if 'def load_dw():\r\n' in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a, t.count(a))
    t = t.replace(a, b)


rep('pair_stages=1, pair_heads=1):\n', 'pair_stages=1, pair_heads=1, pair_sel="cos"):\n')
rep('''        self.pair_heads = pair_heads
''', '''        self.pair_heads = pair_heads
        self.pair_sel = pair_sel
''')
rep('''            ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone() if cvp is not None else S.masked_fill(~hm, -2.0).clone()   # связанные covis события — в первую очередь
''', '''            if self.pair_sel == "cat":
                # отбор как в SIM (hard search по категории): события той же категории, что кандидат, от свежих к старым; затем остальные по свежести
                rec = 1.0 - torch.arange(hh, device=S.device, dtype=S.dtype)[None, None, :] / hh
                ks = (2.0 * same + rec).masked_fill(~hm, -2.0).clone()
            else:
                ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone() if cvp is not None else S.masked_fill(~hm, -2.0).clone()   # связанные covis события — в первую очередь
''')
rep('cfg.get("pair_stages", 1), cfg.get("pair_heads", 1))', 'cfg.get("pair_stages", 1), cfg.get("pair_heads", 1), cfg.get("pair_sel", "cos"))')
rep('"pair_stages", "pair_heads"]}', '"pair_stages", "pair_heads", "pair_sel"]}')
rep('    ap.add_argument("--pair-heads", type=int, default=1,', '    ap.add_argument("--pair-sel", default="cos", choices=["cos", "cat"], help="arch pair: отбор событий — по cos с кандидатом или по категории кандидата и свежести")\n    ap.add_argument("--pair-heads", type=int, default=1,')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM 11.11 far: pair network with category hard search (as SIM: 16 most recent events of the candidate category + 8 last); a third selection principle for diversity; compare with far_ptc24 0.3827, far_hn_e3 0.38153 and their blends; seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pcat24.log & goto :eof)
if not exist runs\far_pcat24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pcat24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --pair-sel cat >> runs_far_pcat24.log 2>&1
)
if exist runs\far_pcat24\submission.parquet echo done > tasks\050a_far_pcat24.done
'''
open(r"D:\avitoTech\competition\tasks\050a_far_pcat24.bat", "w", newline="\r\n", encoding="ascii").write(T)

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_topk": 3, "pair_last": 2, "pair_cv": True, "pair_sel": "cat"}
m = n.build_model(cfg)
B, M, H = 2, 3, 10
cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
c_mask = torch.ones(B, M, dtype=torch.bool)
h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, 7:] = False
c_cat = torch.tensor([[5, 6, 7], [5, 5, 9]])
h_cat = torch.tensor([[1, 5, 2, 5, 3, 5, 6, 5, 5, 1], [5, 5, 5, 5, 5, 5, 5, 5, 5, 5]])
b = {"c_cat": c_cat, "h_cat": h_cat, "pair_cv": torch.zeros(B, M, H)}
x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
x.sum().backward()
print("выход", x.shape, "конечен", bool(torch.isfinite(x).all()))
# проверка отбора напрямую: для кандидата категории 5 в ленте 0 ожидаем последние 2 события (0, 1) + три самых свежих события категории 5 вне последних: 3, 5, 7
same = (c_cat[:, :, None] == h_cat[:, None, :]).float()
rec = 1.0 - torch.arange(H)[None, None, :] / H
ks = (2.0 * same + rec).masked_fill(~h_mask[:, None, :], -2.0).clone()
ks[:, :, :2] = -3.0
print("отбор для ленты 0, кандидат кат. 5:", sorted(ks.topk(3, -1).indices[0, 0].tolist()), "(ожидается [3, 5, 7])")
print("лента 1, маска после 7: кандидат кат. 9 берёт свежие допустимые:", sorted(ks.topk(3, -1).indices[1, 2].tolist()), "(ожидается [2, 3, 4])")
sd = torch.load(r"D:\avitoTech\competition\runs\nn_pair12_e12\model.pt", map_location="cpu", weights_only=False)
pm = n.build_model(sd["cfg"])
print("старая pair-сеть грузится:", pm.load_state_dict(sd["state_dict"], strict=True), "pair_sel по умолчанию:", pm.pair_sel)
