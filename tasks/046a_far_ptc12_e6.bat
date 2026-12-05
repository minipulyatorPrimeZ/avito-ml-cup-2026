@echo off
REM 09.11 far: 8 nearest + 4 last events, 6 epochs; compare with far_ptc24_e6 0.3865 and far_cv_e6 0.3847
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ptc12_e6.log & goto :eof)
if not exist runs\far_ptc12_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ptc12_e6 --aux-pos 0.3 --epochs 6 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_far_ptc12_e6.log 2>&1
)
if exist runs\far_ptc12_e6\submission.parquet echo done > tasks\046a_far_ptc12_e6.done
