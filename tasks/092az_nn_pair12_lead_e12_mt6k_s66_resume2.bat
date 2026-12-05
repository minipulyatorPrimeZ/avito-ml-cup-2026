@echo off
REM 20.11 second resume of 092 (after H15 6-ep tests) (pair mt6k s66, H07) after H15 retriever tests; continues from last.pt; marks both 092ay and 092 done
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_lead_e12_mt6k_s66.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_nn_pair12_lead_e12_mt6k_s66.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_mt6k_s66 --epochs 12 --seed 66 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --max-tokens 6000 --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_mt6k_s66.log 2>&1
)
if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092az_nn_pair12_lead_e12_mt6k_s66_resume2.done
if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092_nn_pair12_lead_e12_mt6k_s66.done
if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092ay_nn_pair12_lead_e12_mt6k_s66_resume.done
