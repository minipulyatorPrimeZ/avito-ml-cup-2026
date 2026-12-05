@echo off
REM 22.11 H11 CF item vectors inside the net (--cfv, 28_cfvec.py; SVD rank 64 of the covis graph per causal bucket), seed 22, 3 ep (~1.1 h); compare with far_imlp_s22; judge val2 q>0.9 + far val + j_far_trim.py + cfd_probe.py
if not exist D:\avitoTech\feats\cfv\P2.npz (echo features not ready >> runs_far_cfv_s22.log & goto :eof)
if not exist runs\far_cfv_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_cfv_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --cfv --seed 22 >> runs_far_cfv_s22.log 2>&1
)
if exist runs\far_cfv_s22\submission.parquet if not exist runs\far_cfv_s22\val2_pred.parquet %PY% eval_val2.py runs\far_cfv_s22 >> runs_far_cfv_s22.log 2>&1
if exist runs\far_cfv_s22\submission.parquet if not exist runs\far_cfv_s22\val2_pred_v3.parquet %PY% eval_val2.py runs\far_cfv_s22 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_cfv_s22.log 2>&1
if exist runs\far_cfv_s22\val2_pred_v3.parquet echo done > tasks\092azag_far_cfv_s22.done
