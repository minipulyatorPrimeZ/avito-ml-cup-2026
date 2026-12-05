@echo off
REM 11.11 pair with dropout 0.05 (transformer with hist-norm: +0.0006 +- 0.0003 on val2). Base far_ptc12 (val 0.38368, val2 0.33834; val2 seed noise of a paired difference +-0.0003). Judge on val2 (paired_v2.py) and far val
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pdo05.log & goto :eof)
if not exist runs\far_pdo05\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pdo05 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --dropout 0.05 >> runs_far_pdo05.log 2>&1
)
if exist runs\far_pdo05\submission.parquet echo done > tasks\0615d_far_pdo05.done
