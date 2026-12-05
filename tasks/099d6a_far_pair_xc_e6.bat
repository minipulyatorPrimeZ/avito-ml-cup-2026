@echo off
REM 26.11 far pair Muon (fixed WSD) + xcols; vs far_muon_fix_e6 (ablation of far_hz_e6 gain)
if not exist runs\far_pair_xc_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pair_xc_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 --arch pair --pair-cv --pair-topk 8 --pair-last 4 --xcols >> runs_far_pair_xc_e6.log 2>&1
)
if exist runs\far_pair_xc_e6\submission.parquet if not exist runs\far_pair_xc_e6\val2_pred.parquet %PY% eval_val2.py runs\far_pair_xc_e6 >> runs_far_pair_xc_e6.log 2>&1
if exist runs\far_pair_xc_e6\submission.parquet if not exist runs\far_pair_xc_e6\val2_pred_v3.parquet %PY% eval_val2.py runs\far_pair_xc_e6 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_pair_xc_e6.log 2>&1
if exist runs\far_pair_xc_e6\val2_pred_v3.parquet echo done > tasks\099d6a_far_pair_xc_e6.done
