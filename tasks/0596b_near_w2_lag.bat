@echo off
REM 11.11 near transformer 3 ep with --ist-lag (train istat lagged 7-9 days like test); hypothesis: the net over-trusts fresh stats; compare with near_w2_base by day; seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_near_w2_lag.log & goto :eof)
if not exist runs\near_w2_lag\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\near_w2_lag --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --hist-norm --ist-eval-window 2 --exclude-dir %FEATS%\train --ist-lag >> runs_near_w2_lag.log 2>&1
)
if exist runs\near_w2_lag\submission.parquet echo done > tasks\0596b_near_w2_lag.done
