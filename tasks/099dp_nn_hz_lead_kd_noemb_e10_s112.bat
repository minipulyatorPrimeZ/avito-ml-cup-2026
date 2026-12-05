@echo off
REM 05.12 H35 near student: s94 recipe + --hist-noemb (teacher hz7L), seed 112, OOF; counted ONLY if far test H35 passes (Kt >= +0.0010); code from repo_new
if not exist D:\avitoTech\feats\teach_hz7L\DONE exit /b
if not exist D:\avitoTech\competition\runs\nn_hz_lead_kd_noemb_e10_s112\submission.parquet (
  pushd D:\avitoTech\repo_new
  %PY% nn_rank.py train --data "%DATA%" --out D:\avitoTech\competition\runs\nn_hz_lead_kd_noemb_e10_s112 --seed 112 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --exclude-dir D:\avitoTech\feats\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_hz7L --hist-noemb --heartbeat 180 >> D:\avitoTech\competition\runs_nn_hz_lead_kd_noemb_e10_s112.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\nn_hz_lead_kd_noemb_e10_s112\submission.parquet echo done > tasks\099dp_nn_hz_lead_kd_noemb_e10_s112.done
