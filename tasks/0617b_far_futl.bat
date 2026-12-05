@echo off
REM 12.11 same with LATE post-feed events only (5 earliest dropped: less 'browsed similar items after the click'). Compare with 0617a: if late ~ all, the gain is intent, not a copy of the click. Hypothesis (privileged information, like the ranker head): a head trained to predict what the user looked at AFTER the feed (next train feed's history; candidates excluded; far mode: only successors within days 0-8) teaches the shared encoder the user's current intent; oracle on held-out train: +0.014 NDCG over the net (immediately after +0.020, later +0.007). Prediction: far val / val2 q>0.9 +0.001..+0.003 vs far_tau3 (0.38474). Refuted if <= +0.0005.
if not exist D:\avitoTech\feats\fut\DONE (echo fut targets not ready >> runs_far_futl.log & goto :eof)
if not exist runs\far_futl\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_futl --aux-pos 0.3 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-fut 0.3 --fut-col 1 >> runs_far_futl.log 2>&1
)
if exist runs\far_futl\submission.parquet echo done > tasks\0617b_far_futl.done
