@echo off
REM 08.11 far validation: 6 epochs with covis, seed 21 (far_e3_cv 0.38117, far_e6 without covis 0.38099). Baseline for wider-net tests at full length
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_cv_e6.log & goto :eof)
if not exist runs\far_cv_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_cv_e6 --aux-pos 0.3 --epochs 6 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 >> runs_far_cv_e6.log 2>&1
)
if exist runs\far_cv_e6\submission.parquet echo done > tasks\031_far_cv_e6.done
