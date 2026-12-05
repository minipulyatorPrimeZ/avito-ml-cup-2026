@echo off
REM 25.11 arch hz (hivaze-style, own code) d192 + xcols, far 6 ep; vs far_muon_fix_e6
if not exist runs\far_hz_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hz_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 --arch hz --d 192 --heads 4 --xcols --pair-cv >> runs_far_hz_e6.log 2>&1
)
if exist runs\far_hz_e6\submission.parquet echo done > tasks\099d5a_far_hz_e6.done
