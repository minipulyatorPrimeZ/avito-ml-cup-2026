@echo off
REM 27.11 near hz + channel, 12 ep, seed 89
if not exist runs\nn_hz_lead_e12_s89\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_e12_s89 --seed 89 --epochs 12 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --exclude-dir %FEATS%\train >> runs_nn_hz_lead_e12_s89.log 2>&1
)
if exist runs\nn_hz_lead_e12_s89\submission.parquet echo done > tasks\099d9_nn_hz_lead_e12_s89.done
