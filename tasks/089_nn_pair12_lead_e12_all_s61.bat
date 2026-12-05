@echo off
REM 17.11 pair + tower + lead, 12 ep, all 512 files (~3.3 h)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e12_all_s61.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e12_all_s61.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_all_s61\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_all_s61 --epochs 12 --seed 61 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_all_s61.log 2>&1
)
if exist runs\nn_pair12_lead_e12_all_s61\submission.parquet echo done > tasks\089_nn_pair12_lead_e12_all_s61.done
