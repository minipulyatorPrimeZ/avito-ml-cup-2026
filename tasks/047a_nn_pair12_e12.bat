@echo off
REM 10.11 near: pair network 8 nearest + 4 last events, 12 epochs, seed 32, without the 32 feature files; second pair member of the final blend (far: 12 events ~ 24 events at 6 epochs, -0.0007 +- 0.0008)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair12_e12.log & goto :eof)
if not exist runs\nn_pair12_e12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_e12 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 32 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --exclude-dir %FEATS%\train >> runs_nn_pair12_e12.log 2>&1
)
if exist runs\nn_pair12_e12\submission.parquet echo done > tasks\047a_nn_pair12_e12.done
