@echo off
REM 08.11 near model: 16 epochs, istat+EMA+covis, seed 18, with history LayerNorm (no collapses), without the 32 feature files (OOF for the next stack); compare with nn_cv_e12 0.38983
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e16.log & goto :eof)
if not exist runs\nn_cv_e16\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e16 --aux-pos 0.3 --epochs 16 --eval-every 20000 --seed 18 --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\train >> runs_nn_cv_e16.log 2>&1
)
if exist runs\nn_cv_e16\submission.parquet echo done > tasks\037_nn_cv_e16.done
