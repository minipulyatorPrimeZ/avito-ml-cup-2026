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


rep('pair_topk=0, pair_last=0, pair_cv=False):\n', 'pair_topk=0, pair_last=0, pair_cv=False, pair_stages=1):\n')
rep('''        self.pair_cv = pair_cv
''', '''        self.pair_cv = pair_cv
        self.pair_stages = pair_stages
''')
rep('''            self.pair_ctx = nn.TransformerEncoder(ctx, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
''', '''            self.pair_ctx = nn.TransformerEncoder(ctx, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            if pair_stages > 1:   # второй проход: кандидат, уточнённый первым проходом и соседями по ленте, заново смотрит на те же события
                self.pair2_c = nn.Linear(d, p)
                self.pair2_h = nn.Linear(d, p)
                self.pair2_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1 + q))
                self.pair2_out = nn.Sequential(nn.Linear(d + d + 2 * q + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
                ctx2 = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
                self.pair2_ctx = nn.TransformerEncoder(ctx2, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
''')
a0 = t.index('        cpe = self.pair_c(cand)[:, :, None, :].expand(-1, -1, hp.shape[2], -1)')
b0 = t.index('    def forward(self, b, both=False):')
new = '''        hsel = hp
        u = self.pair_user(un)[:, None, :].expand(-1, cand.shape[1], -1)

        def stage(cin, fc, fh, fg, fout, fctx):
            """Один проход: для каждой пары вес внимания и вектор; пулинг двумя температурами и счётчик совпадений."""
            hv = fh(hsel) if fh is not None else hsel
            cpe = fc(cin)[:, :, None, :].expand(-1, -1, hv.shape[2], -1)
            out = fg(torch.cat([cpe, hv, cpe * hv, ext], -1))
            a = out[..., 0].float()
            v = out[..., 1:].float()
            al = a.masked_fill(~hm, -1e4)
            z1 = (torch.softmax(al, -1)[..., None] * v).sum(2)
            z2 = (torch.softmax(al * 3.0, -1)[..., None] * v).sum(2)
            cnt = (torch.sigmoid(a) * hm.float()).sum(-1, keepdim=True).log1p()
            x = fout(torch.cat([cin, u.to(cin.dtype), z1.to(cin.dtype), z2.to(cin.dtype), cnt.to(cin.dtype)], -1))
            return fctx(x, src_key_padding_mask=~c_mask)

        x = stage(cand, self.pair_c, None, self.pair_g, self.pair_out, self.pair_ctx)
        if self.pair_stages > 1:
            x = x + stage(x, self.pair2_c, self.pair2_hp, self.pair2_g, self.pair2_out, self.pair2_ctx)
        return x

'''.replace("\n", nl)
t = t[:a0] + new + t[b0:]
rep('''                self.pair2_h = nn.Linear(d, p)
''', '''                self.pair2_hp = nn.Linear(p, p)      # проекции событий считаются один раз (pair_h), второй проход переводит их в своё пространство
''')
rep('cfg.get("pair_cv", False))', 'cfg.get("pair_cv", False), cfg.get("pair_stages", 1))')
rep('"pair_last", "pair_cv"]}', '"pair_last", "pair_cv", "pair_stages"]}')
rep('    ap.add_argument("--pair-cv", action="store_true",', '    ap.add_argument("--pair-stages", type=int, default=1, help="arch pair: сколько проходов парного внимания")\n    ap.add_argument("--pair-cv", action="store_true",')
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
for t_, n, c, a in [("043a_far_ptc2", "far_ptc2", "09.11 far: pair network with TWO attention stages (capacity by depth); baseline far_ptc 0.3826 at equal train loss check, seed 21", "--pair-topk 32 --pair-last 16 --pair-stages 2"),
                    ("043b_far_ptc96", "far_ptc96", "09.11 far: pair network sees 64 nearest + 32 last events (capacity by information); baseline far_ptc 0.3826, seed 21", "--pair-topk 64 --pair-last 32")]:
    open(rf"D:\avitoTech\competition\tasks\{t_}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t_))

c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nlc = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
assert x.count(anchor) == 1
note = ("**Итоги pair-2 (09.11 17:20).** far_pt_e6 0.3833 против far_cv_e6 0.3847: −0.0014 ± 0.0009 (−0.0024 / −0.0004), бленд +0.0004 ± 0.0006; с 3 до 6 эпох +0.0015 (у трансформера +0.0035) — гипотеза «ей длинное обучение полезнее» опровергнута. Train-loss хуже на тех же шагах (5.514 против 5.497) и val хуже: это недостаток ёмкости, а не обобщение. "
        "far_ptc (парный covis) 0.3826: к far_pt +0.0008 ± 0.0006 (+0.0009 / +0.0008, одинаково по дням, но 1.3σ); к трансформеру far_hn_e3 +0.0011 ± 0.0009. Проверка данных: сумма парных значений = агрегат cv256 (corr 1.00000), поймана ошибка индексов. Дальше: ёмкость: 043a far_ptc2 (два прохода внимания), 043b far_ptc96 (64+32 события), база far_ptc." + nlc + nlc)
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
for st, tk, pc_ in ((1, 4, True), (2, 4, True), (2, 0, False)):
    cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_hist": False, "pair_topk": tk, "pair_last": 2 if tk else 0, "pair_cv": pc_, "pair_stages": st}
    m = n.build_model(cfg)
    B, M, H = 3, 7, 11
    cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
    hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
    cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
    c_mask = torch.ones(B, M, dtype=torch.bool); c_mask[0, 5:] = False
    h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, 6:] = False; h_mask[2, :] = False
    b = {"c_cat": torch.randint(0, 50, (B, M)), "h_cat": torch.randint(0, 50, (B, H))}
    if pc_:
        b["pair_cv"] = torch.zeros(B, M, H); b["pair_cv"][0, 0, 9] = 5.0
    x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
    x.sum().backward()
    miss = [k for k, q in m.named_parameters() if k.startswith("pair") and q.grad is None]
    print("стадий", st, "topk", tk, "выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "без градиента:", miss, "параметров", sum(q.numel() for k, q in m.named_parameters() if k.startswith("pair")))
tr = n.build_model({**cfg, "arch": "trans", "pair_topk": 0, "pair_last": 0, "pair_cv": False, "pair_stages": 1})
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
