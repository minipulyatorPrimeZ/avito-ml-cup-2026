@echo off
REM 15.11 near transformer with item tower, 12 ep (~4 h), second seed. First seeds: pair s45 0.39286, transformer s46 0.39209; ensemble with towers x2 + 2 stack5 val 0.39477
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_imlp_s48.log & goto :eof)
if not exist runs\nn_cv_imlp_s48\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_imlp_s48 --epochs 12 --seed 48 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train >> runs_nn_cv_imlp_s48.log 2>&1
)
if exist runs\nn_cv_imlp_s48\submission.parquet echo done > tasks\087a_nn_cv_imlp_s48.done
