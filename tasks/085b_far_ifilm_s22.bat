@echo off
REM 15.11 category-conditioned item tower (FiLM bias on hidden layer by category; starts equal to --item-mlp). Hypothesis: content is read differently per category. 3 ep; compare with far_imlp s21/s22/s23 (far val and val2 q>0.9), base far_f32 seeds
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_ifilm_s22.log & goto :eof)
if not exist runs\far_ifilm_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_ifilm_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --item-film --seed 22 >> runs_far_ifilm_s22.log 2>&1
)
if exist runs\far_ifilm_s22\submission.parquet echo done > tasks\085b_far_ifilm_s22.done
