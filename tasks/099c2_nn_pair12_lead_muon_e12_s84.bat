@echo off
REM 25.11 pair + channel + Muon, no KD; vs s55, s57, s79
if not exist runs\nn_pair12_lead_muon_e12_s84\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_muon_e12_s84 --epochs 12 --seed 84 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_muon_e12_s84.log 2>&1
)
if exist runs\nn_pair12_lead_muon_e12_s84\submission.parquet echo done > tasks\099c2_nn_pair12_lead_muon_e12_s84.done
