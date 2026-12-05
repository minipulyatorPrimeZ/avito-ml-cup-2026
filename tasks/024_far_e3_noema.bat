@echo off
REM 08.11 far validation: far without EMA: does EMA help at distance (near: +0.0017 val, -0.0004 public)?
if not exist runs\far_e3_noema\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e3_noema --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --istat --day-max 8 --ist-eval-window 2 >> runs_far_e3_noema.log 2>&1
)
if exist runs\far_e3_noema\submission.parquet echo done > tasks\024_far_e3_noema.done
