@echo off
REM 08.11 far: history LayerNorm + lr 2e-3 (without the LayerNorm lr 2e-3 collapsed); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_hn_lr2.log & goto :eof)
if not exist runs\far_hn_lr2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hn_lr2 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --lr 2e-3 >> runs_far_hn_lr2.log 2>&1
)
if exist runs\far_hn_lr2\submission.parquet echo done > tasks\036d_far_hn_lr2.done
