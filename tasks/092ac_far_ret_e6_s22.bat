@echo off
REM 20.11 H15 decisive test: retriever teacher (--aux-ret 0.5 --ret-feat), far pair + tower, 6 ep, seed 22 (~2.3 h); base far_imlp_e6 (s21 0.38902) / far_imlp_e6_s22 (0.38851); judge K-far (cfd_probe.py), far val, val2 q>0.9
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_ret_e6_s22.log & goto :eof)
if not exist runs\far_ret_e6_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ret_e6_s22 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --aux-ret 0.5 --ret-feat --seed 22 >> runs_far_ret_e6_s22.log 2>&1
)
if exist runs\far_ret_e6_s22\submission.parquet if not exist runs\far_ret_e6_s22\val2_pred.parquet %PY% eval_val2.py runs\far_ret_e6_s22 >> runs_far_ret_e6_s22.log 2>&1
if exist runs\far_ret_e6_s22\submission.parquet if not exist runs\far_ret_e6_s22\val2_pred_v3.parquet %PY% eval_val2.py runs\far_ret_e6_s22 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_ret_e6_s22.log 2>&1
if exist runs\far_ret_e6_s22\val2_pred_v3.parquet echo done > tasks\092ac_far_ret_e6_s22.done
