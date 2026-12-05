import os

D = r"D:\avitoTech\competition\tasks"
n, t = "far_past2", "071b_far_past2"
c = ("14.11 rerun after NaN fix (gap NaN when the previous feed had the same timestamp; far_past collapsed to 0.1986). "
     "Past impressions of the same user (25_past.py, --past). Base far_tau3w1 (0.38585). Prediction <= +0.0005 overall; "
     "confirmed if >= +0.001 overall or >= +0.003 on feeds with past; refuted if <= +0.0003")
T = ("@echo off\r\n"
     f"REM {c}\r\n"
     f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
     f"if not exist D:\\avitoTech\\feats\\past_nn\\DONE (echo past not ready >> runs_{n}.log & goto :eof)\r\n"
     f"if not exist runs\\{n}\\submission.parquet (\r\n"
     f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --past "
     f"--day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 >> runs_{n}.log 2>&1\r\n"
     ")\r\n"
     f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
print(T)
