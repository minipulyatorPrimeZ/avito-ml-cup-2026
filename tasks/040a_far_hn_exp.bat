@echo off
REM 09.11 far: main loss only on candidates at or above the last click of the feed (below it exposure is not guaranteed); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_hn_exp.log & goto :eof)
if not exist runs\far_hn_exp\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hn_exp --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --exposed >> runs_far_hn_exp.log 2>&1
)
if exist runs\far_hn_exp\submission.parquet echo done > tasks\040a_far_hn_exp.done
