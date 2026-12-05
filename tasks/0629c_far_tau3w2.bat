@echo off
REM 13.11 pair 8+4 far 3 ep, aux tau 3 with aux weight 2.0. Public: tau3 vs tau10 +0.0008, weight 1.0 vs 0.3 +0.0026 (val +0.0013). Is the ranker-head weight still under-tuned? Base far_tau3w1 (0.38585)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_tau3w2.log & goto :eof)
if not exist runs\far_tau3w2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_tau3w2 --aux-pos 2.0 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_far_tau3w2.log 2>&1
)
if exist runs\far_tau3w2\submission.parquet echo done > tasks\0629c_far_tau3w2.done
