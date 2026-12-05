@echo off
REM 10.11 far: hybrid network (transformer + pair attention 16+8 events in one model); does a single model get the blend gain? baselines: far_ptc24 0.3827, far_hn_e3 0.38153, their blend 0.38363; seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_hyb24.log & goto :eof)
if not exist runs\far_hyb24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hyb24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch hybrid --pair-cv --pair-topk 16 --pair-last 8 >> runs_far_hyb24.log 2>&1
)
if exist runs\far_hyb24\submission.parquet echo done > tasks\048a_far_hyb24.done
