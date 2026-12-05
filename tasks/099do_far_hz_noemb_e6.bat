@echo off
REM 05.12 H35: far hz + --hist-noemb (history events without embedding kept), seed 21, 6 ep, vs far_hz_e6; code from repo_new (main c37b5a0)
if not exist D:\avitoTech\competition\runs\far_hz_noemb_e6\submission.parquet (
  pushd D:\avitoTech\repo_new
  %PY% nn_rank.py train --data "%DATA%" --out D:\avitoTech\competition\runs\far_hz_noemb_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 --arch hz --d 192 --heads 4 --xcols --pair-cv --hist-noemb --heartbeat 180 >> D:\avitoTech\competition\runs_far_hz_noemb_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_noemb_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_noemb_e6\val2_pred.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_noemb_e6 >> D:\avitoTech\competition\runs_far_hz_noemb_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_noemb_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_noemb_e6\val2_pred_v3.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_noemb_e6 --v2 D:\avitoTech\val3 --tag v3 >> D:\avitoTech\competition\runs_far_hz_noemb_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_noemb_e6\val2_pred_v3.parquet echo done > tasks\099do_far_hz_noemb_e6.done
