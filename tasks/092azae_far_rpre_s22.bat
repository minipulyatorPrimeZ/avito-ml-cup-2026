@echo off
REM 22.11 R-pre (H20) seed 22: stage 1 = 1/3 epoch ranker head only (--main-w 0), stage 2 = far base 3 ep from stage-1 weights; compare with far_imlp_s22; judge j_far_trim.py (Kt) + val2 q>0.9 + far val + cat_decomp.py
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_rpre_s22.log & goto :eof)
if not exist runs\far_rpre1_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_rpre1_s22 --aux-pos 1.0 --aux-tau 3 --main-w 0 --epochs 1 --train-every 3 --eval-every 100000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --seed 22 >> runs_far_rpre_s22.log 2>&1
)
if not exist runs\far_rpre1_s22\submission.parquet goto :eof
if not exist runs\far_rpre_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_rpre_s22 --init-from runs\far_rpre1_s22 --init-from-ckpt last --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --seed 22 >> runs_far_rpre_s22.log 2>&1
)
if exist runs\far_rpre_s22\submission.parquet if not exist runs\far_rpre_s22\val2_pred.parquet %PY% eval_val2.py runs\far_rpre_s22 >> runs_far_rpre_s22.log 2>&1
if exist runs\far_rpre_s22\submission.parquet if not exist runs\far_rpre_s22\val2_pred_v3.parquet %PY% eval_val2.py runs\far_rpre_s22 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_rpre_s22.log 2>&1
if exist runs\far_rpre_s22\val2_pred_v3.parquet echo done > tasks\092azae_far_rpre_s22.done
