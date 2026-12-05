@echo off
REM 05.12 J2: student on joint teacher A+B with channel preserved (teach_j2cp = hz7L + 0.5*(g146 - hz7L) minus channel projection), 10 ep; judge K vs s94/s96
if not exist D:\avitoTech\feats\teach_j2cp\DONE exit /b
if not exist runs\nn_hz_lead_kdj2_e10_s107\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_kdj2_e10_s107 --seed 107 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --exclude-dir %FEATS%\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_j2cp >> runs_nn_hz_lead_kdj2_e10_s107.log 2>&1
)
if exist runs\nn_hz_lead_kdj2_e10_s107\submission.parquet echo done > tasks\099dl_nn_hz_lead_kdj2_e10_s107.done
