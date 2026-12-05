@echo off
REM 08.11 far: GELU + dropout 0.05 (with ReLU this collapsed at step 6000); is the collapse gone?
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_gelu_do05.log & goto :eof)
if not exist runs\far_gelu_do05\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_gelu_do05 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --act gelu --dropout 0.05 >> runs_far_gelu_do05.log 2>&1
)
if exist runs\far_gelu_do05\submission.parquet echo done > tasks\035_far_gelu_do05.done
