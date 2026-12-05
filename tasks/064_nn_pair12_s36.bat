@echo off
REM 12.11 night: --aux-pos 1.0 (far_tau3w1 +0.0011, blend +0.0013). 12.11: --aux-tau 3 added (better on far val and val2 for both families). 11.11 near: pair network 8+4 events, 8 epochs, seed 36, without the 32 feature files: third pair12 seed for the final ensemble (GPU filler)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair12_s36.log & goto :eof)
if not exist runs\nn_pair12_s36\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_s36 --aux-pos 1.0 --aux-tau 3 --epochs 8 --eval-every 15000 --seed 36 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --exclude-dir %FEATS%\train >> runs_nn_pair12_s36.log 2>&1
)
if exist runs\nn_pair12_s36\submission.parquet echo done > tasks\064_nn_pair12_s36.done
