import os

D = r"D:\avitoTech\competition\tasks"
T = (
    "@echo off\r\n"
    "REM {c}\r\n"
    "if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
    "if not exist runs\\{n}\\submission.parquet (\r\n"
    "  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-loss pl --aux-k {k} --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_{n}.log 2>&1\r\n"
    ")\r\n"
    "if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
H = ("13.11 ranker head as a sequential choice (Plackett-Luce over the first {k} ranker places) instead of ListNet softmax(-rank/3). "
     "Hypothesis: the ranker's value is in the exact order of its top places (tau 30 < 10 < 3 = 1); PL passes that order exactly. "
     "Base far_tau3w1 (0.38585). Prediction +0.0005..+0.0015; refuted if <= +0.0003")
for t, n, k in (("070b_far_pl5", "far_pl5", 5), ("070c_far_pl10", "far_pl10", 10)):
    open(os.path.join(D, t + ".bat"), "wb").write(T.format(c=H.format(k=k), n=n, k=k, t=t).encode("ascii"))
    print("ok", t)
