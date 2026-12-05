@echo off
REM 02.12 H26: hz student of the logit-pooled 7-hz teacher, all files, 10 ep
if not exist D:\avitoTech\feats\teach_hz7L\DONE exit /b
if not exist runs\nn_hz_lead_kd_all_e10_s102\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_kd_all_e10_s102 --seed 102 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_hz7L >> runs_nn_hz_lead_kd_all_e10_s102.log 2>&1
)
if exist runs\nn_hz_lead_kd_all_e10_s102\submission.parquet echo done > tasks\099dg_nn_hz_lead_kd_all_e10_s102.done
