@echo off
REM 09.11 far: pair network sees only 16 nearest + 8 last events (does selection carry the signal?); baseline far_ptc 0.3826, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc24.log & goto :eof)
if not exist runs\far_ptc24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 >> runs_far_ptc24.log 2>&1
)
if exist runs\far_ptc24\submission.parquet echo done > tasks\044b_far_ptc24.done
