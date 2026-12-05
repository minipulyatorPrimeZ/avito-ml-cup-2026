@echo off
REM 09.11 far: only 8 nearest + 4 last events: fewer events gave equal val and better train loss (96: 0.3798, 48: 0.3826, 24: 0.3827); where does the trend stop?
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc12.log & goto :eof)
if not exist runs\far_ptc12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_far_ptc12.log 2>&1
)
if exist runs\far_ptc12\submission.parquet echo done > tasks\045a_far_ptc12.done
