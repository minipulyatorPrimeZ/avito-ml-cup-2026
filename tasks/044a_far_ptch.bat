@echo off
REM 09.11 far: pair network with 4 independent attention heads (single attention pool may be the bottleneck: depth did not help, more events made train loss worse); baseline far_ptc 0.3826, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptch.log & goto :eof)
if not exist runs\far_ptch\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptch --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 32 --pair-last 16 --pair-heads 4 >> runs_far_ptch.log 2>&1
)
if exist runs\far_ptch\submission.parquet echo done > tasks\044a_far_ptch.done
