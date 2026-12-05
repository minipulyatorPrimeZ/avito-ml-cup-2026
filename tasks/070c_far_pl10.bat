@echo off
REM 13.11 ranker head as a sequential choice (Plackett-Luce over the first 10 ranker places) instead of ListNet softmax(-rank/3). Hypothesis: the ranker's value is in the exact order of its top places (tau 30 < 10 < 3 = 1); PL passes that order exactly. Base far_tau3w1 (0.38585). Prediction +0.0005..+0.0015; refuted if <= +0.0003
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pl10.log & goto :eof)
if not exist runs\far_pl10\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pl10 --aux-pos 1.0 --aux-loss pl --aux-k 10 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_far_pl10.log 2>&1
)
if exist runs\far_pl10\submission.parquet echo done > tasks\070c_far_pl10.done
