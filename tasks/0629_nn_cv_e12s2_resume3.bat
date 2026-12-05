@echo off
REM 12.11 third resume (paused for the aux-tau tests); 11.11 second resume of 038 (paused again for the lag test). 09.11 near model for the final ensemble: 12 epochs, istat+EMA+covis, history LayerNorm, seed 19, without the 32 feature files
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e12s2.log & goto :eof)
if not exist runs\nn_cv_e12s2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e12s2 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 19 --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\train >> runs_nn_cv_e12s2.log 2>&1
)
if exist runs\nn_cv_e12s2\submission.parquet echo done > tasks\0629_nn_cv_e12s2_resume3.done
