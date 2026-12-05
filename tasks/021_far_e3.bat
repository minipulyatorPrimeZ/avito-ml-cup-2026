@echo off
REM 08.11 far validation: far base: istat + EMA, 3 epochs, train only 06-14.09, val 8-10 days later (like private)
if not exist runs\far_e3\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e3 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --day-max 8 --ist-eval-window 2 >> runs_far_e3.log 2>&1
)
if exist runs\far_e3\submission.parquet echo done > tasks\021_far_e3.done
