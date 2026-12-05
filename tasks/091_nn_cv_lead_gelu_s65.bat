@echo off
REM 19.11 near transformer + tower + lead, GELU (H10), seed 65, 12 ep (~4 h); judge K/R vs s50_w48, s54, s56
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_gelu_s65.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_gelu_s65.log & goto :eof)
if not exist runs\nn_cv_lead_gelu_s65\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_gelu_s65 --epochs 12 --seed 65 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --act gelu --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_gelu_s65.log 2>&1
)
if exist runs\nn_cv_lead_gelu_s65\submission.parquet echo done > tasks\091_nn_cv_lead_gelu_s65.done
