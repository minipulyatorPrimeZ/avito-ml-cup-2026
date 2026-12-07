@echo off
REM 06.12 H36b resume after H37: Muon width theory - far hz d384 heads 6 with lr 1e-3*sqrt(192/384)=7.1e-4 (W384 at lr 1e-3: Kt -1.40)
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if not exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\submission.parquet (
  pushd D:\avitoTech\repo_new
  %PY% nn_rank.py train --data "%DATA%" --out D:\avitoTech\competition\runs\far_hz_d384_lr71_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 7.1e-4 --arch hz --d 384 --heads 6 --xcols --pair-cv --heartbeat 180 >> D:\avitoTech\competition\runs_far_hz_d384_lr71_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\val2_pred.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_d384_lr71_e6 >> D:\avitoTech\competition\runs_far_hz_d384_lr71_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\submission.parquet if not exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\val2_pred_v3.parquet (
  pushd D:\avitoTech\repo_new
  %PY% eval_val2.py D:\avitoTech\competition\runs\far_hz_d384_lr71_e6 --v2 D:\avitoTech\val3 --tag v3 >> D:\avitoTech\competition\runs_far_hz_d384_lr71_e6.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\far_hz_d384_lr71_e6\val2_pred_v3.parquet echo done > tasks\099dt_far_hz_d384_lr71_e6_resume.done
