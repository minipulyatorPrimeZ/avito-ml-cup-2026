@echo off
REM 09.11 far: pair network 16+8 events, 6 epochs; baseline far_cv_e6 0.38470 (does it keep up at full training length, and does the blend gain stay?)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc24_e6.log & goto :eof)
if not exist runs\far_ptc24_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc24_e6 --aux-pos 0.3 --epochs 6 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 >> runs_far_ptc24_e6.log 2>&1
)
if exist runs\far_ptc24_e6\submission.parquet echo done > tasks\045b_far_ptc24_e6.done
