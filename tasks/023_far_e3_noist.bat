@echo off
REM 08.11 far validation: far without item/user stats from train: do train statistics survive 8-10 days?
if not exist runs\far_e3_noist\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e3_noist --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --day-max 8 --ist-eval-window 2 >> runs_far_e3_noist.log 2>&1
)
if exist runs\far_e3_noist\submission.parquet echo done > tasks\023_far_e3_noist.done
