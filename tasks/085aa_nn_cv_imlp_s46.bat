@echo off
REM 15.11 near transformer with item tower, 12 ep (~4 h); tower never tested in transformer (CPU test ok 15.11). Far tests of --item-mlp (pair): 6 ep +0.0009 single, val2 +0.0005; candidate member of the final ensemble
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_imlp_s46.log & goto :eof)
if not exist runs\nn_cv_imlp_s46\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_imlp_s46 --epochs 12 --seed 46 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train >> runs_nn_cv_imlp_s46.log 2>&1
)
if exist runs\nn_cv_imlp_s46\submission.parquet echo done > tasks\085aa_nn_cv_imlp_s46.done
