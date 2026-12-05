@echo off
REM 21.11 mechanism control: ranker head trained on a RANDOM permutation inside the feed each step (--aux-shuffle: dense gradient without ranker knowledge), seed 21, 3 ep (~1.1 h); compare with far_imlp (head) and far_nohead (no head); judge j_far_trim.py + val2 + far val
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_shufhead.log & goto :eof)
if not exist runs\far_shufhead\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_shufhead --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --aux-shuffle --seed 21 >> runs_far_shufhead.log 2>&1
)
if exist runs\far_shufhead\submission.parquet if not exist runs\far_shufhead\val2_pred.parquet %PY% eval_val2.py runs\far_shufhead >> runs_far_shufhead.log 2>&1
if exist runs\far_shufhead\submission.parquet if not exist runs\far_shufhead\val2_pred_v3.parquet %PY% eval_val2.py runs\far_shufhead --v2 D:\avitoTech\val3 --tag v3 >> runs_far_shufhead.log 2>&1
if exist runs\far_shufhead\val2_pred_v3.parquet echo done > tasks\092azabf_far_shufhead.done
