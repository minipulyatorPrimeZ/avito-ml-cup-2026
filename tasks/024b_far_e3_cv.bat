@echo off
REM 08.11 far validation: far_e3 + --covis (item-item co-visitation in train histories, 16_covis.py), same seed 21.
REM Waits up to 60 min for D:\avitoTech\feats\covis_nn\DONE (16_covis.py runs on CPU separately).
powershell -NoProfile -Command "$t=0; while (-not (Test-Path 'D:\avitoTech\feats\covis_nn\DONE') -and $t -lt 3600) { Start-Sleep 30; $t+=30 }"
if not exist D:\avitoTech\feats\covis_nn\DONE (
  echo covis features not ready - skip >> runs_far_e3_cv.log
  goto :eof
)
if not exist runs\far_e3_cv\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_e3_cv --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 >> runs_far_e3_cv.log 2>&1
)
if exist runs\far_e3_cv\submission.parquet echo done > tasks\024b_far_e3_cv.done
