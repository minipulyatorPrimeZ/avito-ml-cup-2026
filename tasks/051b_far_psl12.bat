@echo off
REM 11.11 far: as far_psl24 with 8+4 events; baseline far_ptc12 0.3837, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_psl12.log & goto :eof)
if not exist runs\far_psl12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_psl12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --pair-sel learn >> runs_far_psl12.log 2>&1
)
if exist runs\far_psl12\submission.parquet echo done > tasks\051b_far_psl12.done
