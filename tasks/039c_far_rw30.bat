@echo off
REM 09.11 far: randomized train feeds (same distribution as val/test) get weight W; prod head loss off for them; baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\rnd.npz (echo rnd weights not ready >> runs_far_rw30.log & goto :eof)
if not exist runs\far_rw30\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_rw30 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --rnd-w 30 >> runs_far_rw30.log 2>&1
)
if exist runs\far_rw30\submission.parquet echo done > tasks\039c_far_rw30.done
