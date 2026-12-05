@echo off
REM 21.11 H19: ranker head also trained WITHIN (feed, category) groups (--aux-wcat 1.0, same head output, tau 3): dense target where we lose most (order inside category); far pair + tower, 3 ep, seed 21 (~1.1 h); base far_imlp s21/s22/s23; judge cfd_probe.py
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_wcat.log & goto :eof)
if not exist runs\far_wcat\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_wcat --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --aux-wcat 1.0 --seed 21 >> runs_far_wcat.log 2>&1
)
if exist runs\far_wcat\submission.parquet if not exist runs\far_wcat\val2_pred.parquet %PY% eval_val2.py runs\far_wcat >> runs_far_wcat.log 2>&1
if exist runs\far_wcat\submission.parquet if not exist runs\far_wcat\val2_pred_v3.parquet %PY% eval_val2.py runs\far_wcat --v2 D:\avitoTech\val3 --tag v3 >> runs_far_wcat.log 2>&1
if exist runs\far_wcat\val2_pred_v3.parquet echo done > tasks\092azabc_far_wcat.done
