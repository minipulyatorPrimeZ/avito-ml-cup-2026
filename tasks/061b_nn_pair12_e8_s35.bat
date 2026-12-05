@echo off
REM 11.11 near: pair 8+4 events, 8 epochs (pair curves plateau by ~6.5 ep: pair12_e12 0.3894 at 150k), seed 35, without the 32 feature files; ensemble member (replaces 061 pair12_e16)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair12_e8_s35.log & goto :eof)
if not exist runs\nn_pair12_e8_s35\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_e8_s35 --aux-pos 0.3 --epochs 8 --eval-every 15000 --seed 35 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --exclude-dir %FEATS%\train >> runs_nn_pair12_e8_s35.log 2>&1
)
if exist runs\nn_pair12_e8_s35\submission.parquet echo done > tasks\061b_nn_pair12_e8_s35.done
