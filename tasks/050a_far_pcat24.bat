@echo off
REM 11.11 far: pair network with category hard search (as SIM: 16 most recent events of the candidate category + 8 last); a third selection principle for diversity; compare with far_ptc24 0.3827, far_hn_e3 0.38153 and their blends; seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pcat24.log & goto :eof)
if not exist runs\far_pcat24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pcat24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --pair-sel cat >> runs_far_pcat24.log 2>&1
)
if exist runs\far_pcat24\submission.parquet echo done > tasks\050a_far_pcat24.done
