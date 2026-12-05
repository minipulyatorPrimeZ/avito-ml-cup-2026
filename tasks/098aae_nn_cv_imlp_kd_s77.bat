@echo off
REM 23.11 H25 student: trans s46 recipe + distill T4; vs s46, s48
if not exist D:\avitoTech\feats\teach_T4\DONE (echo teacher not ready >> runs_nn_cv_imlp_kd_s77.log & goto :eof)
if not exist runs\nn_cv_imlp_kd_s77\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_imlp_kd_s77 --epochs 12 --seed 77 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4 >> runs_nn_cv_imlp_kd_s77.log 2>&1
)
if exist runs\nn_cv_imlp_kd_s77\submission.parquet echo done > tasks\098aae_nn_cv_imlp_kd_s77.done
