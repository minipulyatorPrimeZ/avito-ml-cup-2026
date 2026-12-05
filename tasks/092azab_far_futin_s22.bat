@echo off
REM 21.11 H16 LUPI pilot: privileged input --fut-in (max cos to user events after the feed, train only, next feed day <= 8), evaluated without it; far pair + tower, 3 ep, seed 22 (~1.1 h); base far_imlp s21/s22/s23; judge cfd_probe.py
if not exist D:\avitoTech\feats\fut\DONE (echo features not ready >> runs_far_futin_s22.log & goto :eof)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_futin_s22.log & goto :eof)
if not exist runs\far_futin_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_futin_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --fut-in --seed 22 >> runs_far_futin_s22.log 2>&1
)
if exist runs\far_futin_s22\submission.parquet if not exist runs\far_futin_s22\val2_pred.parquet %PY% eval_val2.py runs\far_futin_s22 >> runs_far_futin_s22.log 2>&1
if exist runs\far_futin_s22\submission.parquet if not exist runs\far_futin_s22\val2_pred_v3.parquet %PY% eval_val2.py runs\far_futin_s22 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_futin_s22.log 2>&1
if exist runs\far_futin_s22\val2_pred_v3.parquet echo done > tasks\092azab_far_futin_s22.done
