@echo off
REM 12.11 transformer with aux tau 3: does the sharper ranker target help the other family too? Base far_hn_e3 (val 0.38153)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_htau3.log & goto :eof)
if not exist runs\far_htau3\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_htau3 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm  --aux-tau 3 >> runs_far_htau3.log 2>&1
)
if exist runs\far_htau3\submission.parquet echo done > tasks\0616b_far_htau3.done
