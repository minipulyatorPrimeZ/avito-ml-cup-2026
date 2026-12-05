@echo off
REM 08.11 far validation, baseline far_e3_cv (0.38117, seed 21): two history encoder layers instead of one
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_cv_hl2.log & goto :eof)
if not exist runs\far_cv_hl2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_cv_hl2 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-layers 2 >> runs_far_cv_hl2.log 2>&1
)
if exist runs\far_cv_hl2\submission.parquet echo done > tasks\029_far_cv_hl2.done
