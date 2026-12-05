@echo off
REM 19.11 pair + tower + lead, 16 ep (090: e16 > e12 on K/R/val), all 512 files, seed 68 (~4.8 h): second all-files pair
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e16_all_s68.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e16_all_s68.log & goto :eof)
if not exist runs\nn_pair12_lead_e16_all_s68\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e16_all_s68 --epochs 16 --seed 68 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e16_all_s68.log 2>&1
)
if exist runs\nn_pair12_lead_e16_all_s68\submission.parquet echo done > tasks\092b_nn_pair12_lead_e16_all_s68.done
