@echo off
REM 24.11 new member recipe: channel + Muon lr 1e-3 + WSD + distill T4
if not exist runs\nn_cv_lead_mkd_s80\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_mkd_s80 --epochs 12 --seed 80 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --opt muon --sched wsd --lr 1e-3 --wd 0.02 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4 >> runs_nn_cv_lead_mkd_s80.log 2>&1
)
if exist runs\nn_cv_lead_mkd_s80\submission.parquet echo done > tasks\099b_nn_cv_lead_mkd_s80.done
