@echo off
REM 09.11 far: pair architecture, hard search (32 nearest + 16 last events per candidate, as in SIM); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_pt.log & goto :eof)
if not exist runs\far_pt\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pt --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16 >> runs_far_pt.log 2>&1
)
if exist runs\far_pt\submission.parquet echo done > tasks\041c_far_pt.done
