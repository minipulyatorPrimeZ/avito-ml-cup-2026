@echo off
REM 09.11 far: 11 last events + 1 nearest, 3 epochs (ablation: does the signal come from recency?); baseline far_ptc12 0.3837
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_last12.log & goto :eof)
if not exist runs\far_last12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_last12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 1 --pair-last 11 >> runs_far_last12.log 2>&1
)
if exist runs\far_last12\submission.parquet echo done > tasks\046d_far_last12.done
