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


rep('''def set_ist_eval_window(w):
''', '''IST_LAG = False      # --ist-lag: строки train получают статистики с отставанием как на тесте (C -> только A, B -> нет)


def set_ist_lag(v):
    global IST_LAG
    IST_LAG = bool(v)
    if IST_LAG:
        log("istat с отставанием: строки C (дни 11-13) видят только A (дни 0-4, отставание 7-9 дней), строки B — нет статистик")


def set_ist_eval_window(w):
''')
rep('''                self.ist_v = day_bucket(t.column("timestamp").to_numpy())     # 0 (A: нет), 1 (B: A), 2 (C: A+B)
''', '''                self.ist_v = day_bucket(t.column("timestamp").to_numpy())     # 0 (A: нет), 1 (B: A), 2 (C: A+B)
                if IST_LAG:
                    self.ist_v = np.where(self.ist_v == 2, 1, 0)
''')
rep('''    cfg["ist_eval_window"] = args.ist_eval_window
    set_ist_eval_window(args.ist_eval_window)
''', '''    cfg["ist_eval_window"] = args.ist_eval_window
    set_ist_eval_window(args.ist_eval_window)
    cfg["ist_lag"] = bool(args.ist_lag)
    set_ist_lag(args.ist_lag)
''')
rep('''    ap.add_argument("--ist-eval-window", type=int, default=3, choices=[1, 2, 3],''', '''    ap.add_argument("--ist-lag", action="store_true",
                    help="istat в train с отставанием как на тесте (7-10 дней): строки C видят только A, строки B — ничего")
    ap.add_argument("--ist-eval-window", type=int, default=3, choices=[1, 2, 3],''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)

T = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --hist-norm --ist-eval-window 2 --exclude-dir %FEATS%\train {a} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
for t_, n, c, a in [("0596a_near_w2_base", "near_w2_base", "11.11 near transformer 3 ep, val evaluated with stats lagged like test (istat A+B, covis P2: 8-10 days); baseline for --ist-lag; seed 21", ""),
                    ("0596b_near_w2_lag", "near_w2_lag", "11.11 near transformer 3 ep with --ist-lag (train istat lagged 7-9 days like test); hypothesis: the net over-trusts fresh stats; compare with near_w2_base by day; seed 21", "--ist-lag")]:
    open(rf"D:\avitoTech\competition\tasks\{t_}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t_))

import sys

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np

import nn_rank as n
from common import parts

n.load_istat()
f = parts(r"D:\avitoTech\competition\competition", "train")[5]
b0 = n.Block(f, None, 256, split="train")
v0 = np.bincount(b0.ist_v, minlength=3)
n.set_ist_lag(True)
b1 = n.Block(f, None, 256, split="train")
v1 = np.bincount(b1.ist_v, minlength=3)
d = b0.day
print("ленты по окну, обычный режим:", v0, " с отставанием:", v1)
print("C-строки (день>=11) в режиме отставания все окно 1:", bool((b1.ist_v[d >= 11] == 1).all()), "; B (5-8) все 0:", bool((b1.ist_v[(d >= 5) & (d <= 8)] == 0).all()))
