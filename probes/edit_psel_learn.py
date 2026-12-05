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


# параметры обучаемой меры отбора (создаются только при pair_sel == "learn": старые чекпойнты грузятся строго)
rep('''        self.pair_sel = pair_sel
''', '''        self.pair_sel = pair_sel
        self.sel_loss = None
        if arch in ("pair", "hybrid") and pair_sel == "learn":
            # обучаемая мера «это событие говорит о кандидате»: cos(A c, A h) + бонус за категорию; старт с сырого cos (A = I).
            # Учится только своей вспомогательной потерей (ранкер «мягкий максимум сходства»), отбор по ней недифференцируем.
            self.sel_A = nn.Parameter(torch.eye(128))
            self.sel_cw = nn.Parameter(torch.zeros(()))
            self.sel_lt = nn.Parameter(torch.tensor(math.log(0.05)))
            self.sel_scale = nn.Parameter(torch.tensor(20.0))
''')
rep('''        hp = self.pair_h(hist)
        hm = h_mask[:, None, :]
''', '''        hp = self.pair_h(hist)
        hm = h_mask[:, None, :]
        self.sel_loss = None
        Sl = None
        if self.pair_sel == "learn":
            with torch.autocast(device_type=cn.device.type, enabled=False):
                cl = F.normalize(cn.float() @ self.sel_A, dim=-1)
                hl = F.normalize(hn.float() @ self.sel_A, dim=-1)
                Sl = torch.einsum("bmd,bhd->bmh", cl, hl) + self.sel_cw * same
                if self.training and "target" in b:
                    has = h_mask.any(1)[:, None]
                    tau = self.sel_lt.exp()
                    r = torch.where(has, tau * torch.logsumexp(Sl.masked_fill(~hm, -1e4) / tau, -1), torch.zeros((), device=Sl.device))
                    r = (r * self.sel_scale).masked_fill(~c_mask, -1e4)
                    y = b["target"].float() * c_mask.float()
                    ok = y.sum(1) > 0
                    if ok.any():
                        lp = r - torch.logsumexp(r, 1, keepdim=True)
                        self.sel_loss = -((lp * y).sum(1)[ok] / y.sum(1)[ok]).mean()
''')
rep('''            if self.pair_sel == "cat":
''', '''            if self.pair_sel == "learn":
                # отбор по обученной мере; связанные covis события — в первую очередь, как в отборе по cos
                ks = (Sl.detach() + ((cvp > 0).float() if cvp is not None else 0.0)).masked_fill(~hm, -2.0).clone()
            elif self.pair_sel == "cat":
''')
rep('''            if model.nxt_loss is not None:
                loss = loss + args.aux_next * model.nxt_loss
            opt.zero_grad(set_to_none=True)''', '''            if model.nxt_loss is not None:
                loss = loss + args.aux_next * model.nxt_loss
            if getattr(model, "sel_loss", None) is not None:
                loss = loss + args.pair_sel_w * model.sel_loss
            opt.zero_grad(set_to_none=True)''')
rep('choices=["cos", "cat"], help="arch pair: отбор событий — по cos с кандидатом или по категории кандидата и свежести")',
    'choices=["cos", "cat", "learn"], help="arch pair: отбор событий — по cos с кандидатом, по категории кандидата и свежести, или по обученной мере")\n'
    '    ap.add_argument("--pair-sel-w", type=float, default=0.2, help="arch pair, --pair-sel learn: вес вспомогательной потери меры отбора")')
if "\nimport math" not in t and "import math\n" not in t.replace("\r\n", "\n"):
    rep("import json", "import json\nimport math")
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv {a} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
for t_, n, c, a in [("051a_far_psl24", "far_psl24", "11.11 far: pair network, events selected by a LEARNED similarity (cos(Ac,Ah)+category bonus, own aux loss); probe: learned metric ranks 0.3474 vs raw cos 0.3423, top-12 overlap 59%; baseline far_ptc24 0.3827, seed 21", "--pair-topk 16 --pair-last 8 --pair-sel learn"),
                    ("051b_far_psl12", "far_psl12", "11.11 far: as far_psl24 with 8+4 events; baseline far_ptc12 0.3837, seed 21", "--pair-topk 8 --pair-last 4 --pair-sel learn")]:
    open(rf"D:\avitoTech\competition\tasks\{t_}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t_))

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_topk": 3, "pair_last": 2, "pair_cv": True, "pair_sel": "learn"}
m = n.build_model(cfg)
m.train()
B, M, H = 3, 6, 12
cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
c_mask = torch.ones(B, M, dtype=torch.bool); c_mask[0, 4:] = False
h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, 7:] = False; h_mask[2, :] = False
tg = torch.zeros(B, M); tg[0, 1] = 1; tg[1, 3] = 1; tg[2, 0] = 1
b = {"c_cat": torch.randint(0, 5, (B, M)), "h_cat": torch.randint(0, 5, (B, H)), "pair_cv": torch.zeros(B, M, H), "target": tg}
x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
print("выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "sel_loss", None if m.sel_loss is None else round(m.sel_loss.item(), 4))
(x.sum() + m.sel_loss).backward()
print("градиент A:", m.sel_A.grad.abs().sum().item() > 0, "tau:", m.sel_lt.grad is not None, "cw:", m.sel_cw.grad is not None)
# главный выход не даёт градиента в A (отбор недифференцируем) — проверка
m.zero_grad()
x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
x.sum().backward()
print("градиент A от основного выхода (ожидается None или 0):", None if m.sel_A.grad is None else m.sel_A.grad.abs().sum().item())
# при A = I и cw = 0 отбор совпадает с отбором по cos
m.eval()
c2 = n.build_model({**cfg, "pair_sel": "cos"})
print("отбор learn при A=I совпадает с cos (проверка по выходу с одинаковыми весами):", end=" ")
sd = {k: v for k, v in m.state_dict().items() if not k.startswith("sel_")}
c2.load_state_dict(sd, strict=True); c2.eval()
with torch.no_grad():
    m.sel_A.copy_(torch.eye(128)); m.sel_cw.zero_()
    x1 = m._pair_forward(b, cn, hn, torch.randn(B, 128) * 0 + 1, cand, hist, c_mask, h_mask)
    x2 = c2._pair_forward(b, cn, hn, torch.randn(B, 128) * 0 + 1, cand, hist, c_mask, h_mask)
print(torch.allclose(x1, x2, atol=1e-5))
sd = torch.load(r"D:\avitoTech\competition\runs\nn_pair12_e12\model.pt", map_location="cpu", weights_only=False)
pm = n.build_model(sd["cfg"])
print("старая pair-сеть грузится:", pm.load_state_dict(sd["state_dict"], strict=True))
