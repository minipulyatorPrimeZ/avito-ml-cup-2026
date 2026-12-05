@echo off
REM 09.11 far: 4 nearest + 2 last events, 3 epochs; where does fewer-is-better stop? (96: 0.3798, 48: 0.3826, 24: 0.3827, 12: 0.3837)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc6.log & goto :eof)
if not exist runs\far_ptc6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc6 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 4 --pair-last 2 >> runs_far_ptc6.log 2>&1
)
if exist runs\far_ptc6\submission.parquet echo done > tasks\046b_far_ptc6.done
