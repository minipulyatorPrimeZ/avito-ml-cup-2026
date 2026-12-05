@echo off
REM 17.11 Fable J #2: near transformer + tower + lead, dropout 0.05, 12 ep (~4-5 h); K criterion: mean >= +0.0006 vs s50_w48/s54
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_do05_s56.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_do05_s56.log & goto :eof)
if not exist runs\nn_cv_lead_do05_s56\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_do05_s56 --epochs 12 --seed 56 --dropout 0.05 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_do05_s56.log 2>&1
)
if exist runs\nn_cv_lead_do05_s56\submission.parquet echo done > tasks\088f_nn_cv_lead_do05_s56.done
