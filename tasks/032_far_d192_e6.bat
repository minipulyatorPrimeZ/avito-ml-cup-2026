@echo off
REM 08.11 far validation: wider net d192, 6 heads, lr 7e-4, 6 epochs, seed 21; compare with far_cv_e6 (is width useful at full training length?)
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_d192_e6.log & goto :eof)
if not exist runs\far_d192_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_d192_e6 --aux-pos 0.3 --epochs 6 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --d 192 --heads 6 --lr 7e-4 >> runs_far_d192_e6.log 2>&1
)
if exist runs\far_d192_e6\submission.parquet echo done > tasks\032_far_d192_e6.done
