@echo off
REM 16.11 near transformer + tower + lead (random-feed stream), seed 54, 12 ep (~5 h); second transformer for the all-lead ensemble
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_s54.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_s54.log & goto :eof)
if not exist runs\nn_cv_lead_s54\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_s54 --epochs 12 --seed 54 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_s54.log 2>&1
)
if exist runs\nn_cv_lead_s54\submission.parquet echo done > tasks\088d_nn_cv_lead_s54.done
