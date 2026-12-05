@echo off
REM 15.11 far pair + item tower + lead (future impressions of the item in other users feeds), seed 22, 3 ep; base far_imlp s21/s22/s23; judge val2 q>0.9 (future until end of 19.09 like private until 29.09)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_lead_s22.log & goto :eof)
if not exist D:\avitoTech\feats\lead\DONE (echo features not ready >> runs_far_lead_s22.log & goto :eof)
if not exist D:\avitoTech\val2\lead\DONE (echo features not ready >> runs_far_lead_s22.log & goto :eof)
if not exist runs\far_lead_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_lead_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead --seed 22 >> runs_far_lead_s22.log 2>&1
)
if exist runs\far_lead_s22\submission.parquet if not exist runs\far_lead_s22\val2_pred.parquet (
  %PY% eval_val2.py runs\far_lead_s22 >> runs_far_lead_s22.log 2>&1
)
if exist runs\far_lead_s22\val2_pred.parquet echo done > tasks\087_wb_far_lead_s22.done
