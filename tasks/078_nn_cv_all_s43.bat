@echo off
REM 14.11 final member: transformer, current config + fp32-sim, ALL 512 train files (no OOF exclusion)
if not exist runs\nn_cv_all_s43\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_all_s43 --aux-pos 1.0 --aux-tau 3 --epochs 12 --eval-every 15000 --seed 43 --ema 0.999 --istat --covis --hist-norm --fp32-sim >> runs_nn_cv_all_s43.log 2>&1
)
if exist runs\nn_cv_all_s43\submission.parquet echo done > tasks\078_nn_cv_all_s43.done
