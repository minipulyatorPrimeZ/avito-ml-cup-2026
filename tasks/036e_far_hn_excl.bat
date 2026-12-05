@echo off
REM 09.11 far: loss where each positive competes only with negatives (other positives do not suppress it); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_hn_excl.log & goto :eof)
if not exist runs\far_hn_excl\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hn_excl --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --loss excl >> runs_far_hn_excl.log 2>&1
)
if exist runs\far_hn_excl\submission.parquet echo done > tasks\036e_far_hn_excl.done
