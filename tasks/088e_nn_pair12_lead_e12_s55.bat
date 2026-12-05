@echo off
REM 17.11 Fable J #1: near pair + tower + lead, 12 ep (~3.1 h); K criterion: mean >= +0.0006 vs s49_w48/s52
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e12_s55.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e12_s55.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_s55\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_s55 --epochs 12 --seed 55 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_s55.log 2>&1
)
if exist runs\nn_pair12_lead_e12_s55\submission.parquet echo done > tasks\088e_nn_pair12_lead_e12_s55.done
