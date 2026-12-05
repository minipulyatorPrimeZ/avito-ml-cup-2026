@echo off
REM 15.11 Fable D1: decisive capacity test, pair x2 width with lr 1/width, 6 ep; base far_imlp_e6 0.38902 / _s22 0.38851; yes if val2 q>0.9 >= +0.0012 to both and far val >= +0.0015
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_d256_e6.log & goto :eof)
if not exist runs\far_d256_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_d256_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000 >> runs_far_d256_e6.log 2>&1
)
if not exist runs\far_d256_e6\submission.parquet (
  echo retry with max-tokens 8000 >> runs_far_d256_e6.log
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_d256_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000 --max-tokens 8000 >> runs_far_d256_e6.log 2>&1
)
if exist runs\far_d256_e6\submission.parquet if not exist runs\far_d256_e6\val2_pred.parquet (
  %PY% eval_val2.py runs\far_d256_e6 >> runs_far_d256_e6.log 2>&1
)
if exist runs\far_d256_e6\val2_pred.parquet echo done > tasks\087_x_far_d256_e6.done
