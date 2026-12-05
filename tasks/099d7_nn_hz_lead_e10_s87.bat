@echo off
REM 25.11 near hz (hivaze-style, own code) + channel + Muon WSD, 10 ep, seed 87
if not exist runs\nn_hz_lead_e10_s87\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_e10_s87 --seed 87 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv >> runs_nn_hz_lead_e10_s87.log 2>&1
)
if exist runs\nn_hz_lead_e10_s87\submission.parquet echo done > tasks\099d7_nn_hz_lead_e10_s87.done
