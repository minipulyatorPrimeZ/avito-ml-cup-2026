import os

D = r"D:\avitoTech\competition\tasks"
n, t = "far_past", "070d_far_past"
c = ("13.11 past impressions of the same user (25_past.py, --past): what was shown in earlier train feeds and skipped/clicked. "
     "Signal is real (z-mean of positives 0.26 at 9-40 days) but post-hoc over nets = 0; inside the net is the real test. "
     "Base far_tau3w1 (0.38585). Prediction <= +0.0005 overall; confirmed if >= +0.001 overall or >= +0.003 on feeds with past; refuted if <= +0.0003")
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
print("ok")
