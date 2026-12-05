@echo off
REM 16.11 near transformer + tower + lead, 12 ep (~4 h); lead stream lead_rnd; far pair public: lead2 - imlp2 = +0.0038
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_s50.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_s50.log & goto :eof)
if not exist runs\nn_cv_lead_s50\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_s50 --epochs 12 --seed 50 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_s50.log 2>&1
)
if exist runs\nn_cv_lead_s50\submission.parquet echo done > tasks\088a_nn_cv_lead_s50.done
