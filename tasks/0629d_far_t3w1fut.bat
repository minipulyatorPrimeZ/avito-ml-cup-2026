@echo off
REM 13.11 pair 8+4 far 3 ep, aux tau 3 weight 1.0 plus future-intent head (--aux-fut 0.3). Public: eq_far_fut vs eq_far_t3 +0.0016 (val +0.0003, val2 q>0.9 +0.0007). Do the two privileged signals add up? Base far_tau3w1 (0.38585)
if not exist D:\avitoTech\feats\fut\DONE (echo fut targets not ready >> runs_far_t3w1fut.log & goto :eof)
if not exist runs\far_t3w1fut\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_t3w1fut --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-fut 0.3 >> runs_far_t3w1fut.log 2>&1
)
if exist runs\far_t3w1fut\submission.parquet echo done > tasks\0629d_far_t3w1fut.done
