@echo off
REM 25.11 far pair Muon with fixed WSD cooldown; vs far_muon_lr1_e6
if not exist runs\far_muon_fix_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_muon_fix_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_far_muon_fix_e6.log 2>&1
)
if exist runs\far_muon_fix_e6\submission.parquet echo done > tasks\099d5b_far_muon_fix_e6.done
