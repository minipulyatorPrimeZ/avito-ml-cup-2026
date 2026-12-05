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


rep('''        if arch == "pair":   # вторая архитектура''', '''        if arch in ("pair", "hybrid"):   # вторая архитектура''')
rep('''            if pair_stages > 1:   # второй проход''', '''            if arch == "hybrid":   # гибрид: трансформер и парное внимание в одной сети, смешение их представлений кандидата
                self.hyb_mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            if pair_stages > 1:   # второй проход''')
rep('''        if self.arch == "pair":
            self.nxt_loss = None
            x = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask)
        else:
''', '''        if self.arch == "pair":
            self.nxt_loss = None
            x = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask)
        elif self.arch == "hybrid":
            self.nxt_loss = None
            xp = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask)
            utok = (self.user(un) + self.user_type)[:, None, :]
            mem = torch.cat([utok, hist], 1)
            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)
            mem = self.hist_enc(mem, src_key_padding_mask=~mmask)
            xt = self.dec(cand, mem, tgt_key_padding_mask=~c_mask, memory_key_padding_mask=~mmask)
            x = xt + xp + self.hyb_mix(torch.cat([xt, xp], -1))
        else:
''')
rep('choices=["trans", "pair"],', 'choices=["trans", "pair", "hybrid"],')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM 10.11 far: hybrid network (transformer + pair attention 16+8 events in one model); does a single model get the blend gain? baselines: far_ptc24 0.3827, far_hn_e3 0.38153, their blend 0.38363; seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_hyb24.log & goto :eof)
if not exist runs\far_hyb24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hyb24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch hybrid --pair-cv --pair-topk 16 --pair-last 8 >> runs_far_hyb24.log 2>&1
)
if exist runs\far_hyb24\submission.parquet echo done > tasks\048a_far_hyb24.done
'''
open(r"D:\avitoTech\competition\tasks\048a_far_hyb24.bat", "w", newline="\r\n", encoding="ascii").write(T)

c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nlc = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
assert x.count(anchor) == 1
note = ("**Ближняя pair (10.11 05:40).** nn_pair24_e12 (16+8 событий, 12 эп., seed 31, без 32 файлов): лучший 0.38911 (кривая растёт до конца). К nn_cv_e12 −0.0007 ± 0.0010 (день 16 −0.0022, день 18 +0.0009 — как на дальнем val, pair сильнее на дальнем дне), к e16 −0.0009. Бленды: e12 + pair +0.0017 ± 0.0007 (+0.0009 / +0.0027); e12+e16+pair к e12+e16 +0.0008 ± 0.0005; e12+e16+2×pair +0.0011 ± 0.0007; подбор веса на половине: w=0.4 +0.0011 ± 0.0008. "
        "К nn_cv_e8 (паблик 0.3818) e12+e16+pair +0.0033 ± 0.0008 (+0.0016 / +0.0051). Тест гибрида (трансформер + pair в одной сети): 048a far_hyb24." + nlc + nlc)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

print(n.build_model.__doc__ or "")
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "hybrid", "pair_topk": 4, "pair_last": 2, "pair_cv": True}
m = n.build_model(cfg)
print("гибрид собран, параметров", sum(q.numel() for q in m.parameters()))
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
tr = n.build_model({**cfg, "arch": "trans", "pair_topk": 0, "pair_last": 0, "pair_cv": False})
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
