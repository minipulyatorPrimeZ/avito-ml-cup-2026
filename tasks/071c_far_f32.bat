@echo off
REM 14.11 Fable audit finding 1: einsum under autocast computes the cos matrix in bf16 (step 0.0039), also the top-8 selection key in pair. Train and evaluate with fp32 cos. Base far_tau3w1 0.38585 (and its fp32 re-prediction). Prediction: +0.0003 inference + 0..+0.001 training
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_f32.log & goto :eof)
if not exist runs\far_f32\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_f32 --aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 --fp32-sim >> runs_far_f32.log 2>&1
)
if exist runs\far_f32\submission.parquet echo done > tasks\071c_far_f32.done
