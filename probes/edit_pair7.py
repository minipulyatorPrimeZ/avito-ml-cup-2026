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


rep('pair_cv=False, pair_stages=1):\n', 'pair_cv=False, pair_stages=1, pair_heads=1):\n')
rep('''        self.pair_stages = pair_stages
''', '''        self.pair_stages = pair_stages
        self.pair_heads = pair_heads
''')
rep('''            p, q = 48, 32
''', '''            p, q = 48, 32
            qh = 24                 # при нескольких головах: размер вектора одной головы
            gout = 1 + q if pair_heads == 1 else pair_heads * (1 + qh)
            zdim = 2 * q if pair_heads == 1 else pair_heads * qh
            self.pair_qh = qh
''')
rep('''            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1 + q))
''', '''            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, gout))
''')
rep('''            self.pair_out = nn.Sequential(nn.Linear(d + d + 2 * q + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            ctx =''', '''            self.pair_out = nn.Sequential(nn.Linear(d + d + zdim + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            ctx =''')
rep('''                self.pair2_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1 + q))
                self.pair2_out = nn.Sequential(nn.Linear(d + d + 2 * q + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
''', '''                self.pair2_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, gout))
                self.pair2_out = nn.Sequential(nn.Linear(d + d + zdim + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
''')
rep('''            a = out[..., 0].float()
            v = out[..., 1:].float()
            al = a.masked_fill(~hm, -1e4)
            z1 = (torch.softmax(al, -1)[..., None] * v).sum(2)
            z2 = (torch.softmax(al * 3.0, -1)[..., None] * v).sum(2)
            cnt = (torch.sigmoid(a) * hm.float()).sum(-1, keepdim=True).log1p()
            x = fout(torch.cat([cin, u.to(cin.dtype), z1.to(cin.dtype), z2.to(cin.dtype), cnt.to(cin.dtype)], -1))
''', '''            nh = self.pair_heads
            if nh == 1:
                a = out[..., 0].float()
                v = out[..., 1:].float()
                al = a.masked_fill(~hm, -1e4)
                z1 = (torch.softmax(al, -1)[..., None] * v).sum(2)
                z2 = (torch.softmax(al * 3.0, -1)[..., None] * v).sum(2)
                zs = torch.cat([z1, z2], -1)
            else:                                    # несколько независимых голов: каждая выбирает свой аспект истории
                a = out[..., :nh].float()
                v = out[..., nh:].float().view(*out.shape[:-1], nh, self.pair_qh)
                al = a.masked_fill(~hm[..., None], -1e4)
                zs = (torch.softmax(al, 2)[..., None] * v).sum(2).flatten(-2)
                a = a[..., 0]
            cnt = (torch.sigmoid(a) * hm.float()).sum(-1, keepdim=True).log1p()
            x = fout(torch.cat([cin, u.to(cin.dtype), zs.to(cin.dtype), cnt.to(cin.dtype)], -1))
''')
rep('cfg.get("pair_cv", False), cfg.get("pair_stages", 1))', 'cfg.get("pair_cv", False), cfg.get("pair_stages", 1), cfg.get("pair_heads", 1))')
rep('"pair_cv", "pair_stages"]}', '"pair_cv", "pair_stages", "pair_heads"]}')
rep('    ap.add_argument("--pair-stages", type=int, default=1,', '    ap.add_argument("--pair-heads", type=int, default=1, help="arch pair: сколько независимых голов внимания")\n    ap.add_argument("--pair-stages", type=int, default=1,')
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
for t_, n, c, a in [("044a_far_ptch", "far_ptch", "09.11 far: pair network with 4 independent attention heads (single attention pool may be the bottleneck: depth did not help, more events made train loss worse); baseline far_ptc 0.3826, seed 21", "--pair-topk 32 --pair-last 16 --pair-heads 4"),
                    ("044b_far_ptc24", "far_ptc24", "09.11 far: pair network sees only 16 nearest + 8 last events (does selection carry the signal?); baseline far_ptc 0.3826, seed 21", "--pair-topk 16 --pair-last 8")]:
    open(rf"D:\avitoTech\competition\tasks\{t_}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t_))

c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nlc = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
assert x.count(anchor) == 1
note = ("**Тесты ёмкости pair (09.11 20:05, база far_ptc 0.3826; train-loss усреднён по шагам после разгона: трансформер 5.5701, far_ptc 5.5774).** Глубина: far_ptc2 (два прохода) 0.3820, −0.0007 ± 0.0006, train-loss 5.5781 (тот же) — второй проход ничего не прибавляет. Информация: far_ptc96 (64+32 события) 0.3798, −0.0028 ± 0.0007, train-loss 5.5845 (ХУЖЕ) — больше событий ухудшает и train, и val. "
        "Вывод: дело не в числе проходов и не в недостатке событий; лишние события мешают пулингу. Гипотеза: узкое место — одна голова внимания (одна softmax-смесь на кандидата: при большем числе событий внимание размывается). Трансформер использует 4 головы. Тесты: 044a far_ptch (4 независимые головы), 044b far_ptc24 (16+8 событий: если не хуже 48, сигнал несут ближайшие события). Бленд с far_hn_e3: ptc2 +0.0011 ± 0.0006." + nlc + nlc)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
for st, hd in ((1, 1), (1, 4), (2, 4)):
    cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_topk": 4, "pair_last": 2, "pair_cv": True, "pair_stages": st, "pair_heads": hd}
    m = n.build_model(cfg)
    B, M, H = 3, 7, 11
    cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
    hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
    cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
    c_mask = torch.ones(B, M, dtype=torch.bool)
    h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[2, :] = False
    b = {"c_cat": torch.randint(0, 50, (B, M)), "h_cat": torch.randint(0, 50, (B, H)), "pair_cv": torch.zeros(B, M, H)}
    x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
    x.sum().backward()
    print("стадий", st, "голов", hd, "выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "без градиента:", [k for k, q in m.named_parameters() if k.startswith("pair") and q.grad is None], "выход pair_g", m.pair_g[-1].out_features)
tr = n.build_model({**cfg, "arch": "trans", "pair_topk": 0, "pair_last": 0, "pair_cv": False, "pair_stages": 1, "pair_heads": 1})
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
