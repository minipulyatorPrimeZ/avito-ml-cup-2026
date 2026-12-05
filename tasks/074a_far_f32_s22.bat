@echo off
REM 14.11 seed 22 of the new far base (far_f32 = far_tau3w1 + --fp32-sim, seed 21: 0.38658). Fable report A, H6: seed noise and a multi-seed reference mean, so that +0.001..0.002 effects (aux-hist) can be told from seed luck
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_f32_s22.log & goto :eof)
if not exist runs\far_f32_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_f32_s22 --seed 22 --aux-pos 1.0 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 --fp32-sim >> runs_far_f32_s22.log 2>&1
)
if exist runs\far_f32_s22\submission.parquet echo done > tasks\074a_far_f32_s22.done
