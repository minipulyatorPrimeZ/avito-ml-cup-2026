@echo off
REM 16.11 far pair + tower + lead trained on random-feed stream (like test), seed 22, 3 ep; judge val2 with random-feed stream
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_leadr_s22.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_far_leadr_s22.log & goto :eof)
if not exist D:\avitoTech\val2\lead_rnd\DONE (echo features not ready >> runs_far_leadr_s22.log & goto :eof)
if not exist runs\far_leadr_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_leadr_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead --lead-dir D:\avitoTech\feats\lead_rnd --seed 22 >> runs_far_leadr_s22.log 2>&1
)
if exist runs\far_leadr_s22\submission.parquet if not exist runs\far_leadr_s22\val2_pred_rnd.parquet (
  %PY% eval_val2.py runs\far_leadr_s22 --lead-sub lead_rnd --tag rnd >> runs_far_leadr_s22.log 2>&1
)
if exist runs\far_leadr_s22\val2_pred_rnd.parquet echo done > tasks\087c_far_leadr_s22.done
