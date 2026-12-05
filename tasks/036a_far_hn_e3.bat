@echo off
REM 08.11 far: final LayerNorm on the history encoder (norm_first leaves encoder memory unnormalized); baseline far_e3_cv 0.38117, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_hn_e3.log & goto :eof)
if not exist runs\far_hn_e3\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hn_e3 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm >> runs_far_hn_e3.log 2>&1
)
if exist runs\far_hn_e3\submission.parquet echo done > tasks\036a_far_hn_e3.done
