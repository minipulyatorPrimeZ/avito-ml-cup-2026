@echo off
REM 08.11 far validation: same as far_e3 with another seed: noise level of far comparisons
if not exist runs\far_e3_s2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e3_s2 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 22 --ema 0.999 --istat --day-max 8 --ist-eval-window 2 >> runs_far_e3_s2.log 2>&1
)
if exist runs\far_e3_s2\submission.parquet echo done > tasks\022_far_e3_s2.done
