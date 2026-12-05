@echo off
REM 15.11 third seed of --item-mlp: s21 -0.0006, s22 +0.0016 paired on far val (mean +0.0005 +- 0.0005, grey zone); val2 q>0.9 s21 +0.0019
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_imlp_s23.log & goto :eof)
if not exist runs\far_imlp_s23\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_imlp_s23 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --seed 23 >> runs_far_imlp_s23.log 2>&1
)
if exist runs\far_imlp_s23\submission.parquet if not exist runs\far_imlp_s23\val2_pred.parquet (
  %PY% eval_val2_all.py --only far_imlp_s23 >> runs_val2_imlp.log 2>&1
)
if exist runs\far_imlp_s23\val2_pred.parquet echo done > tasks\083_far_imlp_s23.done
