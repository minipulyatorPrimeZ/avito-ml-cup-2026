@echo off
REM 12.11 night: --aux-pos 1.0 (far_tau3w1 +0.0011, blend +0.0013). 12.11: --aux-tau 3 added (better on far val and val2 for both families). 11.11 near: transformer 12 epochs, istat+EMA+covis, history LayerNorm, seed 20, without the 32 feature files: third transformer seed for the final ensemble (GPU filler for the night)
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e12s3.log & goto :eof)
if not exist runs\nn_cv_e12s3\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e12s3 --aux-pos 1.0 --aux-tau 3 --epochs 12 --eval-every 15000 --seed 20 --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\train >> runs_nn_cv_e12s3.log 2>&1
)
if exist runs\nn_cv_e12s3\submission.parquet echo done > tasks\063_nn_cv_e12s3.done
