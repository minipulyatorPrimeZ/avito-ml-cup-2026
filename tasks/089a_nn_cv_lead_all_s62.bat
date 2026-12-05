@echo off
REM 17.11 transformer + tower + lead, 12 ep, all 512 files (~5 h)
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_all_s62.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_all_s62.log & goto :eof)
if not exist runs\nn_cv_lead_all_s62\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_all_s62 --epochs 12 --seed 62 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_all_s62.log 2>&1
)
if exist runs\nn_cv_lead_all_s62\submission.parquet echo done > tasks\089a_nn_cv_lead_all_s62.done
