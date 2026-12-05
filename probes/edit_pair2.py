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


rep('hist_norm=False, arch="trans"):\n', 'hist_norm=False, arch="trans", pair_hist=False):\n')
rep('''        self.arch = arch
''', '''        self.arch = arch
        self.pair_hist = pair_hist
''')
rep('''            self.pair_g = nn.Sequential(nn.Linear(p + 4, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 1 + q))
''', '''            # вход пары: c, h, c*h, явные сходства. Только c*h не даёт сети важность события самого по себе (тип, давность)
            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1 + q))
''')
rep('''        cp = self.pair_c(cand)[:, :, None, :]
        hp = self.pair_h(hist)[:, None, :, :]
        out = self.pair_g(torch.cat([cp * hp, ext], -1))
''', '''        if self.pair_hist:                    # контекст истории: событие видит соседние события (иначе пары независимы)
            utok = (self.user(un) + self.user_type)[:, None, :]
            mm = torch.cat([torch.ones(hist.shape[0], 1, dtype=torch.bool, device=hist.device), h_mask], 1)
            hist = self.hist_enc(torch.cat([utok, hist], 1), src_key_padding_mask=~mm)[:, 1:]
        H = hist.shape[1]
        cp = self.pair_c(cand)[:, :, None, :]
        hp = self.pair_h(hist)[:, None, :, :]
        cpe = cp.expand(-1, -1, H, -1)
        hpe = hp.expand(-1, cand.shape[1], -1, -1)
        out = self.pair_g(torch.cat([cpe, hpe, cpe * hpe, ext], -1))
''')
rep('cfg.get("hist_norm", False), cfg.get("arch", "trans"))', 'cfg.get("hist_norm", False), cfg.get("arch", "trans"), cfg.get("pair_hist", False))')
rep('"rnd_w", "exposed", "arch"]}', '"rnd_w", "exposed", "arch", "pair_hist"]}')
rep('    ap.add_argument("--arch", default="trans",', '    ap.add_argument("--pair-hist", action="store_true", help="arch pair: сначала энкодер истории, затем парные взаимодействия")\n    ap.add_argument("--arch", default="trans",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM 09.11 far: pair architecture WITH history encoder before the pair layer (ablation against 041a: do events need context of each other?); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_pair_h.log & goto :eof)
if not exist runs\far_pair_h\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pair_h --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-hist >> runs_far_pair_h.log 2>&1
)
if exist runs\far_pair_h\submission.parquet echo done > tasks\041b_far_pair_h.done
'''
open(r"D:\avitoTech\competition\tasks\041b_far_pair_h.bat", "w", newline="\r\n", encoding="ascii").write(T)

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
for ph in (False, True):
    cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_hist": ph}
    m = n.build_model(cfg)
    B, M, H = 3, 7, 11
    cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
    hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
    un = torch.randn(B, 128)
    cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
    c_mask = torch.ones(B, M, dtype=torch.bool); c_mask[0, 5:] = False
    h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, 6:] = False; h_mask[2, :] = False
    b = {"c_cat": torch.randint(0, 50, (B, M)), "h_cat": torch.randint(0, 50, (B, H))}
    x = m._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask)
    x.sum().backward()
    print("pair_hist", ph, "выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "параметров pair_g", sum(p.numel() for p in m.pair_g.parameters()), "градиент в pair_g:", m.pair_g[0].weight.grad is not None)
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
tr = n.build_model({**cfg, "arch": "trans", "pair_hist": False})
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
