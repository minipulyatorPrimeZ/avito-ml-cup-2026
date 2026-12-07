@echo off
REM 06.12 H37: next-event pseudo-feeds from non-feed history events inside hz (d192, as far_hz_e6) - aux-hist 0.5 hist-anchor nonfeed
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if not exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\submission.parquet (
  pushd D:\avitoTech\repo_new
  %PY% nn_rank.py train --data "%DATA%" --out D:\avitoTech\competition\runs\far_hz_nextnf_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3 --arch hz --d 192 --heads 4 --aux-hist 0.5 --hist-anchor nonfeed --xcols --pair-cv --heartbeat 180 >> D:\avitoTech\competition\runs_far_hz_nextnf_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\val2_pred.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_nextnf_e6 >> D:\avitoTech\competition\runs_far_hz_nextnf_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\val2_pred_v3.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_nextnf_e6 --v2 D:\avitoTech\val3 --tag v3 >> D:\avitoTech\competition\runs_far_hz_nextnf_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_nextnf_e6\val2_pred_v3.parquet echo done > tasks\099ds_far_hz_nextnf_e6.done
