@echo off
REM 14.11 nonlinear item content tower (--item-mlp, residual, starts equal to Linear). Hypothesis: new ensembles win on feeds with cold items (judged only by content); a richer content tower helps cold items. Base far_f32 seeds s21/s22/s23 (mean 0.38579); judge by mean of 2 seeds on far val and cold-reweighted far val; refuted if <= +0.0003
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_imlp_s22.log & goto :eof)
if not exist runs\far_imlp_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_imlp_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 22 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp >> runs_far_imlp_s22.log 2>&1
)
if exist runs\far_imlp_s22\submission.parquet echo done > tasks\080b_far_imlp_s22.done
