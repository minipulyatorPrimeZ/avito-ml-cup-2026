@echo off
REM 21.11 resume of 092azb (transformer ReLU + lead + retriever teacher, s72) after LUPI pilot; continues from last.pt; marks both done
if not exist D:\avitoTech\feats\covis_nn\DONE (echo features not ready >> runs_nn_cv_lead_ret_s72.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_cv_lead_ret_s72.log & goto :eof)
if not exist runs\nn_cv_lead_ret_s72\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_lead_ret_s72 --epochs 12 --seed 72 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --aux-ret 0.5 --ret-feat --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd >> runs_nn_cv_lead_ret_s72.log 2>&1
)
if exist runs\nn_cv_lead_ret_s72\submission.parquet echo done > tasks\092azabb_nn_cv_lead_ret_s72_resume.done
if exist runs\nn_cv_lead_ret_s72\submission.parquet echo done > tasks\092azb_nn_cv_lead_ret_s72.done
