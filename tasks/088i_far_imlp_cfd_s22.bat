@echo off
REM 17.11 far pair + tower + cf-drop 0.3 (DropoutNet for cold items), seed 22, 3 ep; base far_imlp s21/s22/s23
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_imlp_cfd_s22.log & goto :eof)
if not exist runs\far_imlp_cfd_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_imlp_cfd_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --cf-drop 0.3 --seed 22 >> runs_far_imlp_cfd_s22.log 2>&1
)
if exist runs\far_imlp_cfd_s22\submission.parquet if not exist runs\far_imlp_cfd_s22\val2_pred.parquet %PY% eval_val2.py runs\far_imlp_cfd_s22 >> runs_far_imlp_cfd_s22.log 2>&1
if exist runs\far_imlp_cfd_s22\submission.parquet if not exist runs\far_imlp_cfd_s22\val2_pred_v3.parquet %PY% eval_val2.py runs\far_imlp_cfd_s22 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_imlp_cfd_s22.log 2>&1
if exist runs\far_imlp_cfd_s22\val2_pred_v3.parquet echo done > tasks\088i_far_imlp_cfd_s22.done
