import os

D = r"D:\avitoTech\competition\tasks"
os.replace(os.path.join(D, "074_nn_pair12_s40.bat"), os.path.join(D, "074_nn_pair12_s40.bat.hold"))
BASE = ("--aux-pos 1.0 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 --fp32-sim")
for t, n, seed in (("074a_far_f32_s22", "far_f32_s22", 22), ("074b_far_f32_s23", "far_f32_s23", 23)):
    c = (f"14.11 seed {seed} of the new far base (far_f32 = far_tau3w1 + --fp32-sim, seed 21: 0.38658). Fable report A, H6: seed noise and a "
         "multi-seed reference mean, so that +0.001..0.002 effects (aux-hist) can be told from seed luck")
    T = ("@echo off\r\n"
         f"REM {c}\r\n"
         f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
         f"if not exist runs\\{n}\\submission.parquet (\r\n"
         f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --seed {seed} {BASE} >> runs_{n}.log 2>&1\r\n"
         ")\r\n"
         f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
    open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
print("ok")
