@echo off
REM 16.11 near pair 8+4 + tower + lead, 8 ep (~2.5 h); lead stream lead_rnd; far pair public: lead2 - imlp2 = +0.0038
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_s49.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_s49.log & goto :eof)
if not exist runs\nn_pair12_lead_s49\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_s49 --epochs 8 --seed 49 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_s49.log 2>&1
)
if exist runs\nn_pair12_lead_s49\submission.parquet echo done > tasks\088_nn_pair12_lead_s49.done
