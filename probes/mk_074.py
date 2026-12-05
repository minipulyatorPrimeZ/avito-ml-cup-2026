import os

D = r"D:\avitoTech\competition\tasks"
t, n = "074_nn_pair12_s40", "nn_pair12_s40"
c = ("14.11 near pair seed (8+4, 8 ep.) with --fp32-sim (far_f32 vs far_tau3w1 +0.0007 +- 0.0006, principled fix of bf16 cos). "
     "Member of the final ensemble; without 32 feature files (OOF for the stack)")
T = ("@echo off\r\n"
     f"REM {c}\r\n"
     f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
     f"if not exist runs\\{n}\\submission.parquet (\r\n"
     f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-tau 3 --epochs 8 --eval-every 15000 --seed 40 --ema 0.999 "
     f"--istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --exclude-dir %FEATS%\\train >> runs_{n}.log 2>&1\r\n"
     ")\r\n"
     f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
print(T)
