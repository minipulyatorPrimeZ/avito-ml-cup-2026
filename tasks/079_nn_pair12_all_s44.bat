@echo off
REM 14.11 final member: pair 8+4, current config + fp32-sim, ALL 512 train files (no OOF exclusion)
if not exist runs\nn_pair12_all_s44\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_all_s44 --aux-pos 1.0 --aux-tau 3 --epochs 8 --eval-every 15000 --seed 44 --ema 0.999 --istat --covis --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim >> runs_nn_pair12_all_s44.log 2>&1
)
if exist runs\nn_pair12_all_s44\submission.parquet echo done > tasks\079_nn_pair12_all_s44.done
