@echo off
REM 09.11 far: pair architecture with pairwise covis as pair input (which event is linked to the candidate); baseline far_pt 0.3818, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc.log & goto :eof)
if not exist runs\far_ptc\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16 --pair-cv >> runs_far_ptc.log 2>&1
)
if exist runs\far_ptc\submission.parquet echo done > tasks\042b_far_ptc.done
