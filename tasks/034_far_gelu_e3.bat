@echo off
REM 08.11 far: GELU instead of ReLU in transformer FFN (hypothesis: dead ReLU causes the collapses); baseline far_e3_cv 0.38117, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_gelu_e3.log & goto :eof)
if not exist runs\far_gelu_e3\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_gelu_e3 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --act gelu >> runs_far_gelu_e3.log 2>&1
)
if exist runs\far_gelu_e3\submission.parquet echo done > tasks\034_far_gelu_e3.done
