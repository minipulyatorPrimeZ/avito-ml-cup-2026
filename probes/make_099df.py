"""02.12 вечер: цель — паблик 0.399 за сутки. Дальние тесты ёмкости (099dd7 b4, 099de d256) — в .hold: их ближние версии идут на аренде.
После ученика s93 своя 3060 учит ещё одного члена ансамбля: ближняя hz d192, 10 эп., все 512 файлов, s102 (~8 ч)."""
import os

T = r"D:\avitoTech\competition\tasks"
for n in ("099dd7_far_hz_b4_e6.bat", "099de_far_hz_d256_e6.bat"):
    p = os.path.join(T, n)
    if os.path.exists(p):
        os.replace(p, p + ".hold")
        print("hold", n)
run, pre = "nn_hz_lead_all_e10_s102", "099df"
FL = (r"--seed 102 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 "
      r"--ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv")
L = ["@echo off", "REM 02.12 near hz member (all files, 10 ep) for the hz ensemble",
     rf"if not exist runs\{run}\submission.parquet (",
     f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {FL} >> runs_{run}.log 2>&1', ")",
     rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done", ""]
body = "\r\n".join(L)
assert all(ord(c) < 128 for c in body)
p = os.path.join(T, f"{pre}_{run}.bat")
assert not os.path.exists(p)
open(p + ".tmp", "wb").write(body.encode("ascii"))
os.replace(p + ".tmp", p)
print(os.path.basename(p))
