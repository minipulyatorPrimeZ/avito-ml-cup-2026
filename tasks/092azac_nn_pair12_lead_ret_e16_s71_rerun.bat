@echo off
REM 21.11 rerun of 092aza (pair e16 + lead + retriever teacher, s71) from scratch: its last.pt was zeros after the 09:33 power cut (stale files in runs\nn_pair12_lead_ret_e16_s71\stale_0933); marks both 092azac and 092aza done
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_ret_e16_s71.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_ret_e16_s71.log & goto :eof)
if not exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_ret_e16_s71 --epochs 16 --seed 71 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --aux-ret 0.5 --ret-feat --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_ret_e16_s71.log 2>&1
)
if exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet echo done > tasks\092azac_nn_pair12_lead_ret_e16_s71_rerun.done
if exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet echo done > tasks\092aza_nn_pair12_lead_ret_e16_s71.done
