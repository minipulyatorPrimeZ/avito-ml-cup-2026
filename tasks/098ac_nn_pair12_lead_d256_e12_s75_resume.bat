@echo off
REM 23.11 resume of 098a (stopped for the scale ladder) | 22.11 HL-1 near pair d256 12 ep (~5 h): width on near nets; vs s55, s57 (e12) and s64, s69 (e16)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_d256_e12_s75.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_d256_e12_s75.log & goto :eof)
if not exist runs\nn_pair12_lead_d256_e12_s75\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_d256_e12_s75 --epochs 12 --seed 75 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000 >> runs_nn_pair12_lead_d256_e12_s75.log 2>&1
)
if not exist runs\nn_pair12_lead_d256_e12_s75\submission.parquet (
  echo retry with max-tokens 8000 >> runs_nn_pair12_lead_d256_e12_s75.log
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_d256_e12_s75 --epochs 12 --seed 75 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000 --max-tokens 8000 >> runs_nn_pair12_lead_d256_e12_s75.log 2>&1
)
if exist runs\nn_pair12_lead_d256_e12_s75\submission.parquet echo done > tasks\098ac_nn_pair12_lead_d256_e12_s75_resume.done
