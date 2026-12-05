@echo off
REM 11.11 near: pair network 16 nearest + 8 last events, 12 epochs, seed 34 (second seed of pair24 for the final ensemble), without the 32 feature files
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair24_s34.log & goto :eof)
if not exist runs\nn_pair24_s34\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair24_s34 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 34 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --exclude-dir %FEATS%\train >> runs_nn_pair24_s34.log 2>&1
)
if exist runs\nn_pair24_s34\submission.parquet echo done > tasks\060_nn_pair24_s34.done
