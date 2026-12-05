"""26.11: абляция — откуда выигрыш far_hz_e6: pair + --xcols (без hz) против far_muon_fix_e6. Если xcols даёт основную часть —
вторая семья ансамбля = pair + xcols (17 it/s против 7.5 у hz). Порядок: 099d6_ (hz s86) < 099d6a < 099d7_."""
import os

T = r"D:\avitoTech\competition\tasks"
FAR = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
       r"--hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 "
       r"--arch pair --pair-cv --pair-topk 8 --pair-last 4 --xcols")
run, pre = "far_pair_xc_e6", "099d6a"
L = ["@echo off", "REM 26.11 far pair Muon (fixed WSD) + xcols; vs far_muon_fix_e6 (ablation of far_hz_e6 gain)",
     rf"if not exist runs\{run}\submission.parquet (",
     f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {FAR} >> runs_{run}.log 2>&1', ")",
     rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred.parquet %PY% eval_val2.py runs\{run} >> runs_{run}.log 2>&1",
     rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred_v3.parquet %PY% eval_val2.py runs\{run} --v2 D:\avitoTech\val3 --tag v3 >> runs_{run}.log 2>&1",
     rf"if exist runs\{run}\val2_pred_v3.parquet echo done > tasks\{pre}_{run}.done", ""]
body = "\r\n".join(L)
assert all(ord(c) < 128 for c in body)
p = os.path.join(T, f"{pre}_{run}.bat")
assert not os.path.exists(p)
open(p + ".tmp", "wb").write(body.encode("ascii"))
os.replace(p + ".tmp", p)
print(os.path.basename(p))
