@echo off
REM 13.11 near member for the final ensemble with the new ranker-head recipe (--aux-pos 1.0 --aux-tau 3: pair12_s36 0.39168, +0.0020 to the old recipe; public +0.0026 on far pairs); pair 16+8, 8 ep, seed 38
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair24_s38.log & goto :eof)
if not exist runs\nn_pair24_s38\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair24_s38 --aux-pos 1.0 --aux-tau 3 --epochs 8 --eval-every 15000 --seed 38 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --exclude-dir %FEATS%\train >> runs_nn_pair24_s38.log 2>&1
)
if exist runs\nn_pair24_s38\submission.parquet echo done > tasks\072_nn_pair24_s38.done
