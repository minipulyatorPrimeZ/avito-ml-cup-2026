@echo off
REM 15.11 decisive 6-epoch check of --item-mlp. 3 ep: far val +0.0005 +- 0.0005 (2 seeds), val2 q>0.9 +0.0015 +- 0.0003 (all 6 seed pairs > 0).
REM Base 6 ep: far_f32_e6 0.38798, far_f32_e6_s22 0.38779. Confirmed if mean of 2 seeds >= +0.0010 far val or val2 q>0.9 >= +0.0010.
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_imlp_e6_s22.log & goto :eof)
if not exist runs\far_imlp_e6_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_imlp_e6_s22 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --seed 22 >> runs_far_imlp_e6_s22.log 2>&1
)
if exist runs\far_imlp_e6_s22\submission.parquet echo done > tasks\084b_far_imlp_e6_s22.done
