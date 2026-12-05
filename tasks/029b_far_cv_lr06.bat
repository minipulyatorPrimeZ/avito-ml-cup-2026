@echo off
REM 08.11 far validation, baseline far_e3_cv (0.38117, seed 21): learning rate 6e-4 instead of 1e-3 (lr 2e-3 collapsed to 0.354, so 1e-3 may be near the stability edge)
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_cv_lr06.log & goto :eof)
if not exist runs\far_cv_lr06\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_cv_lr06 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --lr 6e-4 >> runs_far_cv_lr06.log 2>&1
)
if exist runs\far_cv_lr06\submission.parquet echo done > tasks\029b_far_cv_lr06.done
