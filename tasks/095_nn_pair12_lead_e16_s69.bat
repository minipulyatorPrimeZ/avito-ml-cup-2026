@echo off
REM 19.11 near pair + tower + lead, 16 ep, seed 69 (~4.3 h): second e16 seed (judge K/R vs s55, s57 together with s64), ensemble member
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e16_s69.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e16_s69.log & goto :eof)
if not exist runs\nn_pair12_lead_e16_s69\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e16_s69 --epochs 16 --seed 69 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e16_s69.log 2>&1
)
if exist runs\nn_pair12_lead_e16_s69\submission.parquet echo done > tasks\095_nn_pair12_lead_e16_s69.done
