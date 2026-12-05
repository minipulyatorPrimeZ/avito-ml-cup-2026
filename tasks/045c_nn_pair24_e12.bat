@echo off
REM 09.11 near: pair network 16+8 events, 12 epochs, seed 31, without the 32 feature files; member of the final blend with nn_cv_e12/e16
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_nn_pair24_e12.log & goto :eof)
if not exist runs\nn_pair24_e12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair24_e12 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 31 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --exclude-dir %FEATS%\train >> runs_nn_pair24_e12.log 2>&1
)
if exist runs\nn_pair24_e12\submission.parquet echo done > tasks\045c_nn_pair24_e12.done
