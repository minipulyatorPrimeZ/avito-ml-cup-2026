@echo off
REM 11.11 far: pair 8+4 events, 3 ep, seed 21, --pair-w 2 (pair MLP x2 wider: proj 96, hidden 256, out 64). Hypothesis: pair wins by precise candidate-event matching; if the matching MLP is capacity-limited, train-loss drops and val rises. Base far_ptc12 0.3837 (train-loss 5.5696)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pw12.log & goto :eof)
if not exist runs\far_pw12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pw12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --pair-w 2 >> runs_far_pw12.log 2>&1
)
if exist runs\far_pw12\submission.parquet echo done > tasks\0606_far_pw12.done
