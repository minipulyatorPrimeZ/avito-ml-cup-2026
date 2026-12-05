@echo off
REM 22.11 (GELU closed by public: L9g -0.0006, P0g -0.0006, P1g -0.0001) ReLU transformer + tower + lead, 12 ep, all 512 files, seed 67 (~4.2 h): second all-files transformer
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_all_s67.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_all_s67.log & goto :eof)
if not exist runs\nn_cv_lead_all_s67\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_all_s67 --epochs 12 --seed 67 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_all_s67.log 2>&1
)
if exist runs\nn_cv_lead_all_s67\submission.parquet echo done > tasks\096_nn_cv_lead_all_s67.done
