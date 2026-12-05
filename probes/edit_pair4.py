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


rep('''def load_covis():
''', '''COVIS_PAIR = False    # 19_covis_pair.py: covis для каждой пары (кандидат, событие истории); вход --arch pair
COVIS_PAIR_DIR = Path(r"D:\\avitoTech\\feats\\covis_pair")


def load_covis_pair():
    global COVIS_PAIR
    if not COVIS_PAIR:
        assert (COVIS_PAIR_DIR / "DONE").exists(), f"нет {COVIS_PAIR_DIR / 'DONE'} — сначала 19_covis_pair.py"
        COVIS_PAIR = True
        log(f"covis_pair: {COVIS_PAIR_DIR}")


def load_covis():
''')
rep('''        self.rq = None
        if RND is not None and split == "train":
''', '''        self.cvp = None
        if COVIS_PAIR:
            zp = np.load(COVIS_PAIR_DIR / split / (Path(path).name + ".npz"))
            sfx = "" if split == "train" else str(max(IST_EVAL_WINDOW, 2))
            self.cvp = (zp["ptr" + sfx], zp["ev" + sfx], zp["v" + sfx].astype(np.float32))
            assert len(self.cvp[0]) == len(self.item) + 1, (path, len(self.cvp[0]), len(self.item))
        self.rq = None
        if RND is not None and split == "train":
''')
rep('''        if self.rq is not None:
            b["rq"] = self.rq[feeds]
''', '''        if self.rq is not None:
            b["rq"] = self.rq[feeds]
        if self.cvp is not None:
            H_ = b["h_mask"].shape[1]
            pm = np.zeros((B, M, H_), np.float32)
            pt, ev, va = self.cvp
            ln = pt[src + 1] - pt[src]
            tot = int(ln.sum())
            if tot:
                idx = np.repeat(pt[src], ln) + (np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln))
                ee = ev[idx].astype(np.int64)
                ok = ee < H_
                pm[np.repeat(r, ln)[ok], np.repeat(c, ln)[ok], ee[ok]] = va[idx[ok]]
            b["pair_cv"] = pm
''')
rep('''    if cfg.get("rnd_w", 1.0) != 1.0:
        load_rnd()
''', '''    if cfg.get("rnd_w", 1.0) != 1.0:
        load_rnd()
    if cfg.get("pair_cv", False):
        load_covis_pair()
''')
rep('pair_hist=False, pair_topk=0, pair_last=0):\n', 'pair_hist=False, pair_topk=0, pair_last=0, pair_cv=False):\n')
rep('''        self.pair_last = pair_last
''', '''        self.pair_last = pair_last
        self.pair_cv = pair_cv
''')
rep('nn.Sequential(nn.Linear(3 * p + 4, 128),', 'nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128),')
rep('''        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        if self.pair_hist:''', '''        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        cvp = b["pair_cv"].float() if self.pair_cv else None
        if self.pair_hist:''')
rep('''            ks = S.masked_fill(~hm, -2.0).clone()
''', '''            ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone() if cvp is not None else S.masked_fill(~hm, -2.0).clone()   # связанные covis события — в первую очередь
''')
rep('''            same = same.gather(-1, idx)
''', '''            same = same.gather(-1, idx)
            cvp = cvp.gather(-1, idx) if cvp is not None else None
''')
rep('''        ext = torch.stack([S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same], -1).to(cand.dtype)
        cpe =''', '''        fs = [S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same]
        if cvp is not None:
            fs += [cvp / 8.0, (cvp > 0).float()]
        ext = torch.stack(fs, -1).to(cand.dtype)
        cpe =''')
rep('cfg.get("pair_topk", 0), cfg.get("pair_last", 0))', 'cfg.get("pair_topk", 0), cfg.get("pair_last", 0), cfg.get("pair_cv", False))')
rep('"pair_topk", "pair_last"]}', '"pair_topk", "pair_last", "pair_cv"]}')
rep('    ap.add_argument("--pair-hist", action="store_true",', '    ap.add_argument("--pair-cv", action="store_true", help="arch pair: covis для каждой пары кандидат x событие (19_covis_pair.py)")\n    ap.add_argument("--pair-hist", action="store_true",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM 09.11 far: pair architecture with pairwise covis as pair input (which event is linked to the candidate); baseline far_pt 0.3818, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc.log & goto :eof)
if not exist runs\far_ptc\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16 --pair-cv >> runs_far_ptc.log 2>&1
)
if exist runs\far_ptc\submission.parquet echo done > tasks\042b_far_ptc.done
'''
open(r"D:\avitoTech\competition\tasks\042b_far_ptc.bat", "w", newline="\r\n", encoding="ascii").write(T)

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import torch

import nn_rank as n

torch.set_num_threads(2)
for pc_, tk in ((False, 4), (True, 4), (True, 0)):
    cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_hist": False, "pair_topk": tk, "pair_last": 2 if tk else 0, "pair_cv": pc_}
    m = n.build_model(cfg)
    B, M, H = 3, 7, 11
    cn = torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1)
    hn = torch.nn.functional.normalize(torch.randn(B, H, 128), dim=-1)
    cand, hist = torch.randn(B, M, 128, requires_grad=True), torch.randn(B, H, 128)
    c_mask = torch.ones(B, M, dtype=torch.bool); h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, 6:] = False
    b = {"c_cat": torch.randint(0, 50, (B, M)), "h_cat": torch.randint(0, 50, (B, H))}
    if pc_:
        b["pair_cv"] = torch.zeros(B, M, H); b["pair_cv"][0, 0, 9] = 5.0
    x = m._pair_forward(b, cn, hn, torch.randn(B, 128), cand, hist, c_mask, h_mask)
    x.sum().backward()
    print("pair_cv", pc_, "topk", tk, "выход", x.shape, "конечен", bool(torch.isfinite(x).all()), "вход pair_g", m.pair_g[0].in_features)
tr = n.build_model({**cfg, "arch": "trans", "pair_topk": 0, "pair_last": 0, "pair_cv": False})
sd = torch.load(r"D:\avitoTech\competition\runs\nn_cv_e16\model.pt", map_location="cpu", weights_only=False)
print("старая сеть:", tr.load_state_dict(sd["state_dict"], strict=True))
