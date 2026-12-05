@echo off
REM 08.11 far validation: far, 6 epochs: does longer training still help at distance?
if not exist runs\far_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e6 --aux-pos 0.3 --epochs 6 --eval-every 10000 --seed 21 --ema 0.999 --istat --day-max 8 --ist-eval-window 2 >> runs_far_e6.log 2>&1
)
if exist runs\far_e6\submission.parquet echo done > tasks\025_far_e6.done
