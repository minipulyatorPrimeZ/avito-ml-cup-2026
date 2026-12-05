@echo off
REM 11.11 far: pair 8+4 events, 3 ep, seed 21, with --pair-jit (random k/2..2k events per batch during training). Hypothesis: TTA over event selections gave +0.0008, so predictions carry variance from the hard top-k boundary; jitter = augmentation that should make one net match its TTA average. Base far_ptc12 0.3837
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pjit12.log & goto :eof)
if not exist runs\far_pjit12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pjit12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --pair-jit >> runs_far_pjit12.log 2>&1
)
if exist runs\far_pjit12\submission.parquet echo done > tasks\0605_far_pjit12.done
