@echo off
REM 19.11 near pair + tower + lead, 16 ep (~4.2 h), seed 64: does pair keep gaining past 12 ep
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e16_s64.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e16_s64.log & goto :eof)
if not exist runs\nn_pair12_lead_e16_s64\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e16_s64 --epochs 16 --seed 64 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e16_s64.log 2>&1
)
if exist runs\nn_pair12_lead_e16_s64\submission.parquet echo done > tasks\090_nn_pair12_lead_e16_s64.done
