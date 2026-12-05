@echo off
REM 27.11 near hz + channel, 12 ep, seed 90
if not exist runs\nn_hz_lead_all_e12_s90\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_all_e12_s90 --seed 90 --epochs 12 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv >> runs_nn_hz_lead_all_e12_s90.log 2>&1
)
if exist runs\nn_hz_lead_all_e12_s90\submission.parquet echo done > tasks\099da_nn_hz_lead_all_e12_s90.done
