@echo off
REM 04.12 H33: gen-2 hz student OOF (teacher = logit pool of 7 gen-1 students teach_kd7L), 10 ep, 2 blocks; judge K vs s94/s96
if not exist D:\avitoTech\feats\teach_kd7L\DONE exit /b
if not exist runs\nn_hz_lead_kd2_e10_s106\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_kd2_e10_s106 --seed 106 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --exclude-dir %FEATS%\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_kd7L >> runs_nn_hz_lead_kd2_e10_s106.log 2>&1
)
if exist runs\nn_hz_lead_kd2_e10_s106\submission.parquet echo done > tasks\099di_nn_hz_lead_kd2_e10_s106.done
