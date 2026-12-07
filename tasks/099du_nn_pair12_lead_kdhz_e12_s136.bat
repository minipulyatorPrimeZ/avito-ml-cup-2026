@echo off
REM 07.12: third family for the mix - pair student of the strong teacher hz7L (pair was only distilled from old weak T4); 12 ep, about 5 h; judge K vs s84 / s94, mix on val
if not exist D:\avitoTech\feats\teach_hz7L\DONE exit /b
if not exist D:\avitoTech\competition\runs\nn_pair12_lead_kdhz_e12_s136\submission.parquet (
  pushd D:\avitoTech\repo_new
  %PY% nn_rank.py train --data "%DATA%" --out D:\avitoTech\competition\runs\nn_pair12_lead_kdhz_e12_s136 --seed 136 --epochs 12 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-topk 8 --pair-last 4 --xcols --pair-cv --exclude-dir D:\avitoTech\feats\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_hz7L --heartbeat 180 >> D:\avitoTech\competition\runs_nn_pair12_lead_kdhz_e12_s136.log 2>&1
  popd
)
if exist D:\avitoTech\competition\runs\nn_pair12_lead_kdhz_e12_s136\submission.parquet echo done > D:\avitoTech\competition\tasks\099du_nn_pair12_lead_kdhz_e12_s136.done
