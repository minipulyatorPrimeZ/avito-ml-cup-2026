import os

D = r"D:\avitoTech\competition\tasks"
PAIR = (
    "@echo off\r\n"
    "REM {c}\r\n"
    "if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
    "if not exist runs\\{n}\\submission.parquet (\r\n"
    "  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-tau 3 --epochs 8 --eval-every 15000 --seed {s} --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk {k} --pair-last {l} --exclude-dir %FEATS%\\train >> runs_{n}.log 2>&1\r\n"
    ")\r\n"
    "if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
TRANS = (
    "@echo off\r\n"
    "REM {c}\r\n"
    "if not exist D:\\avitoTech\\feats\\covis_nn\\DONE (echo covis features not ready >> runs_{n}.log & goto :eof)\r\n"
    "if not exist runs\\{n}\\submission.parquet (\r\n"
    "  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-tau 3 --epochs 12 --eval-every 15000 --seed {s} --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\\train >> runs_{n}.log 2>&1\r\n"
    ")\r\n"
    "if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
C = "13.11 near member for the final ensemble with the new ranker-head recipe (--aux-pos 1.0 --aux-tau 3: pair12_s36 0.39168, +0.0020 to the old recipe; public +0.0026 on far pairs)"
tasks = [
    ("070_nn_pair12_s37", PAIR, dict(n="nn_pair12_s37", s=37, k=8, l=4, c=C + "; pair 8+4, 8 ep, seed 37")),
    ("071_nn_cv_e12s4", TRANS, dict(n="nn_cv_e12s4", s=22, c=C + "; transformer 12 ep, seed 22")),
    ("072_nn_pair24_s38", PAIR, dict(n="nn_pair24_s38", s=38, k=16, l=8, c=C + "; pair 16+8, 8 ep, seed 38")),
    ("073_nn_pair12_s39", PAIR, dict(n="nn_pair12_s39", s=39, k=8, l=4, c=C + "; pair 8+4, 8 ep, seed 39")),
]
for t, tpl, kw in tasks:
    open(os.path.join(D, t + ".bat"), "wb").write(tpl.format(t=t, **kw).encode("ascii"))
    print("ok", t)
