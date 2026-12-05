@echo off
REM 20.11 retriever teacher (--aux-ret 0.5 --ret-feat: InfoNCE 'item was in this user feed' vs same-category items of other feeds + cos feature), far pair + tower, seed 21, 3 ep (~1.2 h); base far_imlp same seed; judge far val, val2 q>0.9, val3
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_ret.log & goto :eof)
if not exist runs\far_ret\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ret --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --aux-ret 0.5 --ret-feat --seed 21 >> runs_far_ret.log 2>&1
)
if exist runs\far_ret\submission.parquet if not exist runs\far_ret\val2_pred.parquet %PY% eval_val2.py runs\far_ret >> runs_far_ret.log 2>&1
if exist runs\far_ret\submission.parquet if not exist runs\far_ret\val2_pred_v3.parquet %PY% eval_val2.py runs\far_ret --v2 D:\avitoTech\val3 --tag v3 >> runs_far_ret.log 2>&1
if exist runs\far_ret\val2_pred_v3.parquet echo done > tasks\092a_far_ret.done
