@echo off
REM 24.11 new member recipe: channel + Muon lr 1e-3 + WSD + distill T4
if not exist runs\nn_pair12_lead_mkd_e12_s79\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_mkd_e12_s79 --epochs 12 --seed 79 --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --opt muon --sched wsd --lr 1e-3 --wd 0.02 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4 >> runs_nn_pair12_lead_mkd_e12_s79.log 2>&1
)
if exist runs\nn_pair12_lead_mkd_e12_s79\submission.parquet echo done > tasks\099a_nn_pair12_lead_mkd_e12_s79.done
