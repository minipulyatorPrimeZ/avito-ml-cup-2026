@echo off
REM 12.11 night: transformer far 3 ep, aux tau 3 with aux weight 1.0 (pair: far_tau3w1 +0.0011 vs far_tau3, blend +0.0013). Base far_htau3 (0.38188)
if not exist runs\far_htau3w1\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_htau3w1 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm >> runs_far_htau3w1.log 2>&1
)
if exist runs\far_htau3w1\submission.parquet echo done > tasks\0629b_far_htau3w1.done
