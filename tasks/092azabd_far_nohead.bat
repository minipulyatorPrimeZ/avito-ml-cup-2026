@echo off
REM 21.11 control for H19: same far net WITHOUT the ranker head, seed 21, 3 ep (~1.1 h): value of the head in todays setup (+0.0056 val when introduced, before covis/istat/pair/tower); base far_imlp s21/s22/s23
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_nohead.log & goto :eof)
if not exist runs\far_nohead\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_nohead --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --seed 21 >> runs_far_nohead.log 2>&1
)
if exist runs\far_nohead\submission.parquet if not exist runs\far_nohead\val2_pred.parquet %PY% eval_val2.py runs\far_nohead >> runs_far_nohead.log 2>&1
if exist runs\far_nohead\submission.parquet if not exist runs\far_nohead\val2_pred_v3.parquet %PY% eval_val2.py runs\far_nohead --v2 D:\avitoTech\val3 --tag v3 >> runs_far_nohead.log 2>&1
if exist runs\far_nohead\val2_pred_v3.parquet echo done > tasks\092azabd_far_nohead.done
