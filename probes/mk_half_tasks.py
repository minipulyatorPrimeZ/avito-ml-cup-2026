T = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --epochs 12 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --train-every 2 --train-offset {o} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
for t, n, o, c in [
    ("0605b_far_ph12a", "far_ph12a", 0, "11.11 data-scaling test: pair 8+4, far, HALF of train files (even), 12 epochs = same steps and lr schedule as far_ptc12_e6 (all files, 6 ep, 0.3858, last-epoch train loss 5.5223). Hypothesis: we are limited by memorizing label noise (d192: train loss lower, val lower; e16: train lower, val flat). If true: val clearly below base (-0.002 or worse) and train loss much lower. If val within 0.001: not data-limited"),
    ("0605c_far_ph12b", "far_ph12b", 1, "11.11 data-scaling test, complementary half (odd files), 12 epochs. With far_ph12a gives: bagging check (blend of two half-data nets vs one full-data net with the same steps) and 2-fold out-of-fold teachers for cross-fit distillation"),
]:
    open(rf"D:\avitoTech\competition\tasks\{t}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, o=o, t=t))
    print("ok", t)
