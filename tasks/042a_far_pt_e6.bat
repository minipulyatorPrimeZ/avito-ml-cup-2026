@echo off
REM 09.11 far: pair architecture (32 nearest + 16 last events), 6 epochs, seed 21; compare with far_cv_e6 0.38470. Hypothesis: train loss was higher than transformer at equal val, so longer training should help it at least as much
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_pt_e6.log & goto :eof)
if not exist runs\far_pt_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pt_e6 --aux-pos 0.3 --epochs 6 --eval-every 12000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16 >> runs_far_pt_e6.log 2>&1
)
if exist runs\far_pt_e6\submission.parquet echo done > tasks\042a_far_pt_e6.done
