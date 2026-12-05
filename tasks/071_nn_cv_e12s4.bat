@echo off
REM 13.11 near member for the final ensemble with the new ranker-head recipe (--aux-pos 1.0 --aux-tau 3: pair12_s36 0.39168, +0.0020 to the old recipe; public +0.0026 on far pairs); transformer 12 ep, seed 22
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e12s4.log & goto :eof)
if not exist runs\nn_cv_e12s4\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e12s4 --aux-pos 1.0 --aux-tau 3 --epochs 12 --eval-every 15000 --seed 22 --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\train >> runs_nn_cv_e12s4.log 2>&1
)
if exist runs\nn_cv_e12s4\submission.parquet echo done > tasks\071_nn_cv_e12s4.done
