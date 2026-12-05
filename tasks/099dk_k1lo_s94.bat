@echo off
REM 05.12 J1: fine-tune on val, 5 user folds, base nn_hz_lead_kd_e10_s94; lr 2e-5 AdamW, 1 ep, no distill, EMA off, predict --ckpt last
if not exist runs\nn_hz_lead_kd_e10_s94\model.pt exit /b
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f0\pred_last.ok (
  %PY% nn_rank.py train --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f0 --seed 940 --epochs 1 --opt adamw --sched wsd --cooldown 0.2 --lr 2e-5 --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --init-from runs\nn_hz_lead_kd_e10_s94 --ft-val-fold 0 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f0\last.pt %PY% nn_rank.py predict --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f0 --ckpt last --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --ft-val-fold 0 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f0\submission.parquet echo ok > runs\k1lo_nn_hz_lead_kd_e10_s94_f0\pred_last.ok
)
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f1\pred_last.ok (
  %PY% nn_rank.py train --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f1 --seed 941 --epochs 1 --opt adamw --sched wsd --cooldown 0.2 --lr 2e-5 --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --init-from runs\nn_hz_lead_kd_e10_s94 --ft-val-fold 1 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f1\last.pt %PY% nn_rank.py predict --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f1 --ckpt last --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --ft-val-fold 1 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f1\submission.parquet echo ok > runs\k1lo_nn_hz_lead_kd_e10_s94_f1\pred_last.ok
)
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f2\pred_last.ok (
  %PY% nn_rank.py train --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f2 --seed 942 --epochs 1 --opt adamw --sched wsd --cooldown 0.2 --lr 2e-5 --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --init-from runs\nn_hz_lead_kd_e10_s94 --ft-val-fold 2 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f2\last.pt %PY% nn_rank.py predict --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f2 --ckpt last --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --ft-val-fold 2 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f2\submission.parquet echo ok > runs\k1lo_nn_hz_lead_kd_e10_s94_f2\pred_last.ok
)
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f3\pred_last.ok (
  %PY% nn_rank.py train --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f3 --seed 943 --epochs 1 --opt adamw --sched wsd --cooldown 0.2 --lr 2e-5 --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --init-from runs\nn_hz_lead_kd_e10_s94 --ft-val-fold 3 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f3\last.pt %PY% nn_rank.py predict --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f3 --ckpt last --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --ft-val-fold 3 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f3\submission.parquet echo ok > runs\k1lo_nn_hz_lead_kd_e10_s94_f3\pred_last.ok
)
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f4\pred_last.ok (
  %PY% nn_rank.py train --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f4 --seed 944 --epochs 1 --opt adamw --sched wsd --cooldown 0.2 --lr 2e-5 --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --init-from runs\nn_hz_lead_kd_e10_s94 --ft-val-fold 4 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f4\last.pt %PY% nn_rank.py predict --data "%DATA%" --out runs\k1lo_nn_hz_lead_kd_e10_s94_f4 --ckpt last --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --ft-val-fold 4 --ft-val-nfold 5 >> runs_k1lo_nn_hz_lead_kd_e10_s94.log 2>&1
  if exist runs\k1lo_nn_hz_lead_kd_e10_s94_f4\submission.parquet echo ok > runs\k1lo_nn_hz_lead_kd_e10_s94_f4\pred_last.ok
)
set K1OK=1
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f0\pred_last.ok set K1OK=0
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f1\pred_last.ok set K1OK=0
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f2\pred_last.ok set K1OK=0
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f3\pred_last.ok set K1OK=0
if not exist runs\k1lo_nn_hz_lead_kd_e10_s94_f4\pred_last.ok set K1OK=0
if "%K1OK%"=="1" echo done > tasks\099dk_k1lo_s94.done
