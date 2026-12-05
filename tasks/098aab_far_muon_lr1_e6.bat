@echo off
REM 23.11 H24 Muon + WSD, far 6 ep, pair, seed 21, lr 1e-3; vs far_imlp_e6; judge j_far_trim.py (Kt) + val2 q>0.9 + far val
if not exist runs\far_muon_lr1_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_muon_lr1_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 >> runs_far_muon_lr1_e6.log 2>&1
)
if exist runs\far_muon_lr1_e6\submission.parquet if not exist runs\far_muon_lr1_e6\val2_pred.parquet %PY% eval_val2.py runs\far_muon_lr1_e6 >> runs_far_muon_lr1_e6.log 2>&1
if exist runs\far_muon_lr1_e6\submission.parquet if not exist runs\far_muon_lr1_e6\val2_pred_v3.parquet %PY% eval_val2.py runs\far_muon_lr1_e6 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_muon_lr1_e6.log 2>&1
if exist runs\far_muon_lr1_e6\val2_pred_v3.parquet echo done > tasks\098aab_far_muon_lr1_e6.done
