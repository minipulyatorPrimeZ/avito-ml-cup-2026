@echo off
REM 23.11 H25 student: pair + channel s55 recipe + distill T4; vs s55, s57 (R)
if not exist D:\avitoTech\feats\teach_T4\DONE (echo teacher not ready >> runs_nn_pair12_lead_kd_e12_s78.log & goto :eof)
if not exist runs\nn_pair12_lead_kd_e12_s78\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_kd_e12_s78 --epochs 12 --seed 78 --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4 >> runs_nn_pair12_lead_kd_e12_s78.log 2>&1
)
if exist runs\nn_pair12_lead_kd_e12_s78\submission.parquet echo done > tasks\098aaf_nn_pair12_lead_kd_e12_s78.done
