import os

D = r"D:\avitoTech\competition\tasks"
t, n = "076_far_f32_e6", "far_f32_e6"
c = ("14.11 reference far base at 6 epochs with the current config (fp32-sim, aux 1.0 tau 3, pair 8+4). Fable A: decisive tests must be "
     "at 6 epochs (3 epochs reward faster learning); old 6-ep references (far_ptc12_e6 0.3858) used the old ranker-head setting")
T = ("@echo off\r\n"
     f"REM {c}\r\n"
     f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
     f"if not exist runs\\{n}\\submission.parquet (\r\n"
     f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 "
     f"--istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim >> runs_{n}.log 2>&1\r\n"
     ")\r\n"
     f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
print("ok")
