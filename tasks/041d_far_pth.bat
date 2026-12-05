@echo off
REM 09.11 far: same plus history encoder before the pair layer (does an event need the context of its neighbours?)
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_pth.log & goto :eof)
if not exist runs\far_pth\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pth --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-topk 32 --pair-last 16 --pair-hist >> runs_far_pth.log 2>&1
)
if exist runs\far_pth\submission.parquet echo done > tasks\041d_far_pth.done
