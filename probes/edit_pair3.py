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


rep('arch="trans", pair_hist=False):\n', 'arch="trans", pair_hist=False, pair_topk=0, pair_last=0):\n')
rep('''        self.pair_hist = pair_hist
''', '''        self.pair_hist = pair_hist
        self.pair_topk = pair_topk
        self.pair_last = pair_last
''')
rep('''        S = torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        ext = torch.stack([S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same], -1).to(cand.dtype)
        if self.pair_hist:''', '''        S = torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        if self.pair_hist:''')
rep('''        H = hist.shape[1]
        cp = self.pair_c(cand)[:, :, None, :]
        hp = self.pair_h(hist)[:, None, :, :]
        cpe = cp.expand(-1, -1, H, -1)
        hpe = hp.expand(-1, cand.shape[1], -1, -1)
        out = self.pair_g(torch.cat([cpe, hpe, cpe * hpe, ext], -1))
''', '''        hp = self.pair_h(hist)
        hm = h_mask[:, None, :]
        if self.pair_topk > 0 and hist.shape[1] > self.pair_topk + self.pair_last:
            # жёсткий отбор (как SIM): события, ближайшие к кандидату по cos, плюс всегда последние — внимание считаем только по ним
            bb, mm_, hh = S.shape
            ks = S.masked_fill(~hm, -2.0).clone()
            ks[:, :, :self.pair_last] = -3.0                 # последние события берём отдельно, без дублей
            top = ks.topk(self.pair_topk, -1).indices
            last = torch.arange(self.pair_last, device=S.device)[None, None, :].expand(bb, mm_, -1)
            idx = torch.cat([last, top], -1)
            S = S.gather(-1, idx)
            same = same.gather(-1, idx)
            hm = hm.expand(-1, mm_, -1).gather(-1, idx)
            hp = hp[torch.arange(bb, device=S.device)[:, None, None], idx]
        else:
            hp = hp[:, None, :, :].expand(-1, cand.shape[1], -1, -1)
        ext = torch.stack([S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same], -1).to(cand.dtype)
        cpe = self.pair_c(cand)[:, :, None, :].expand(-1, -1, hp.shape[2], -1)
        out = self.pair_g(torch.cat([cpe, hp, cpe * hp, ext], -1))
''')
rep('''        hm = h_mask[:, None, :]
        al = a.masked_fill(~hm, -1e4)
''', '''        al = a.masked_fill(~hm, -1e4)
''')
rep('cfg.get("arch", "trans"), cfg.get("pair_hist", False))', 'cfg.get("arch", "trans"), cfg.get("pair_hist", False), cfg.get("pair_topk", 0), cfg.get("pair_last", 0))')
rep('"exposed", "arch", "pair_hist"]}', '"exposed", "arch", "pair_hist", "pair_topk", "pair_last"]}')
rep('    ap.add_argument("--pair-hist", action="store_true",', '    ap.add_argument("--pair-topk", type=int, default=0, help="arch pair: сколько ближайших по cos событий брать на кандидата (0 = все)")\n    ap.add_argument("--pair-last", type=int, default=0, help="arch pair: сколько последних событий брать всегда")\n    ap.add_argument("--pair-hist", action="store_true",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16{a} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
for t_, n, c, a in [("041c_far_pt", "far_pt", "09.11 far: pair architecture, hard search (32 nearest + 16 last events per candidate, as in SIM); baseline far_hn_e3 0.38153, seed 21", ""),
                    ("041d_far_pth", "far_pth", "09.11 far: same plus history encoder before the pair layer (does an event need the context of its neighbours?)", " --pair-hist")]:
    open(rf"D:\avitoTech\competition\tasks\{t_}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t_))

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
for ph, tk in ((False, 0), (False, 4), (True, 4)):
    cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_hist": ph, "pair_topk": tk, "pair_last": 2 if tk else 0}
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
    print("pair_hist", ph, "topk", tk, "выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "град", m.pair_g[0].weight.grad.abs().sum().item() > 0)
# корректность отбора: ближайшие события действительно выбраны
S = torch.tensor([[[0.1, 0.9, 0.2, 0.8, 0.5, 0.7]]])
ks = S.clone(); ks[:, :, :2] = -3.0
top = ks.topk(2, -1).indices
print("отбор (ожидается события 3 и 5 из 2..5):", top.tolist())
tr = n.build_model({**cfg, "arch": "trans", "pair_hist": False, "pair_topk": 0, "pair_last": 0})
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
