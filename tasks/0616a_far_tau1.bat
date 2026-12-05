@echo off
REM 12.11 aux tau 1 (pair 8+4). Monotone so far: tau 30 -0.0023 / tau 10 0 / tau 3 +0.0011 (val2), far val -0.0039 / 0 / +0.0011. Ranker info sits at the very top of its order. Does it keep improving? Base far_ptc12, compare also with far_tau3
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_tau1.log & goto :eof)
if not exist runs\far_tau1\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_tau1 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 1 >> runs_far_tau1.log 2>&1
)
if exist runs\far_tau1\submission.parquet echo done > tasks\0616a_far_tau1.done
