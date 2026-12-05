@echo off
REM 19.11 near pair + tower + lead, 12 ep, max-tokens 6000 (H07, twice the steps), seed 66 (~4.5 h); judge K/R vs s55, s57
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e12_mt6k_s66.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e12_mt6k_s66.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_mt6k_s66 --epochs 12 --seed 66 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --max-tokens 6000 --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_mt6k_s66.log 2>&1
)
if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092_nn_pair12_lead_e12_mt6k_s66.done
