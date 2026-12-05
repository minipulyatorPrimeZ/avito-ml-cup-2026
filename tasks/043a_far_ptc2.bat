@echo off
REM 09.11 far: pair network with TWO attention stages (capacity by depth); baseline far_ptc 0.3826 at equal train loss check, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc2.log & goto :eof)
if not exist runs\far_ptc2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc2 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 32 --pair-last 16 --pair-stages 2 >> runs_far_ptc2.log 2>&1
)
if exist runs\far_ptc2\submission.parquet echo done > tasks\043a_far_ptc2.done
