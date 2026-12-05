@echo off
REM 11.11 near: pair network 8 nearest + 4 last events, 12 epochs, seed 33 (second seed of the strongest pair config; public 0.38228), without the 32 feature files
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair12_s33.log & goto :eof)
if not exist runs\nn_pair12_s33\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_s33 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 33 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --exclude-dir %FEATS%\train >> runs_nn_pair12_s33.log 2>&1
)
if exist runs\nn_pair12_s33\submission.parquet echo done > tasks\049a_nn_pair12_s33.done
