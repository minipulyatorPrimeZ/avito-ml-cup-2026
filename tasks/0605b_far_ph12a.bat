@echo off
REM 11.11 data-scaling test: pair 8+4, far, HALF of train files (even), 12 epochs = same steps and lr schedule as far_ptc12_e6 (all files, 6 ep, 0.3858, last-epoch train loss 5.5223). Hypothesis: we are limited by memorizing label noise (d192: train loss lower, val lower; e16: train lower, val flat). If true: val clearly below base (-0.002 or worse) and train loss much lower. If val within 0.001: not data-limited
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ph12a.log & goto :eof)
if not exist runs\far_ph12a\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ph12a --aux-pos 0.3 --epochs 12 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --train-every 2 --train-offset 0 >> runs_far_ph12a.log 2>&1
)
if exist runs\far_ph12a\submission.parquet echo done > tasks\0605b_far_ph12a.done
