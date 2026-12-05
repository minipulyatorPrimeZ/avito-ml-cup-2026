@echo off
REM 17.11 near pair + tower + lead, 12 ep (~3.1 h), seed 57: second 12-epoch pair
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e12_s57.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e12_s57.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_s57\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_s57 --epochs 12 --seed 57 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_s57.log 2>&1
)
if exist runs\nn_pair12_lead_e12_s57\submission.parquet echo done > tasks\088j_nn_pair12_lead_e12_s57.done
