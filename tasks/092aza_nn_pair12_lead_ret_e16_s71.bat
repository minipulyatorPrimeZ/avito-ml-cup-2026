@echo off
REM 21.11 H15 near: pair + tower + lead + retriever teacher (--aux-ret 0.5 --ret-feat), 16 ep, seed 71 (~5 h); judge K/R/val vs pair e16 s64 (+ s69)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_ret_e16_s71.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_ret_e16_s71.log & goto :eof)
if not exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_ret_e16_s71 --epochs 16 --seed 71 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --aux-ret 0.5 --ret-feat --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_ret_e16_s71.log 2>&1
)
if exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet echo done > tasks\092aza_nn_pair12_lead_ret_e16_s71.done
