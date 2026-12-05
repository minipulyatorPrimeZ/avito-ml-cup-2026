@echo off
REM 11.11 near transformer 3 ep, val evaluated with stats lagged like test (istat A+B, covis P2: 8-10 days); baseline for --ist-lag; seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_near_w2_base.log & goto :eof)
if not exist runs\near_w2_base\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\near_w2_base --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --hist-norm --ist-eval-window 2 --exclude-dir %FEATS%\train  >> runs_near_w2_base.log 2>&1
)
if exist runs\near_w2_base\submission.parquet echo done > tasks\0596a_near_w2_base.done
