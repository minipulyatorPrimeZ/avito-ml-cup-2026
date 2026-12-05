@echo off
REM 12.11 pair, aux tau 3 with aux weight 1.0 (default 0.3): a sharper target has lower entropy, so the effective weight of the aux gradient changed; test whether more weight on the top-of-ranker signal helps. Base far_tau3
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_tau3w1.log & goto :eof)
if not exist runs\far_tau3w1\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_tau3w1 --aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 >> runs_far_tau3w1.log 2>&1
)
if exist runs\far_tau3w1\submission.parquet echo done > tasks\0618c_far_tau3w1.done
