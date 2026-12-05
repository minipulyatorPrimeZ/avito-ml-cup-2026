@echo off
REM 02.12 hz student of 7-hz teacher (KD), fixed lead window, 12 ep; vs s89 (e12 OOF)
if not exist D:\avitoTech\feats\teach_hz7\DONE exit /b
if not exist runs\nn_hz_lead_kd_e12_s93\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_kd_e12_s93 --seed 93 --epochs 12 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --exclude-dir %FEATS%\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_hz7 >> runs_nn_hz_lead_kd_e12_s93.log 2>&1
)
if exist runs\nn_hz_lead_kd_e12_s93\submission.parquet echo done > tasks\099dd6_nn_hz_lead_kd_e12_s93.done
