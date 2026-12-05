@echo off
REM 13.11 past impressions of the same user (25_past.py, --past): what was shown in earlier train feeds and skipped/clicked. Signal is real (z-mean of positives 0.26 at 9-40 days) but post-hoc over nets = 0; inside the net is the real test. Base far_tau3w1 (0.38585). Prediction <= +0.0005 overall; confirmed if >= +0.001 overall or >= +0.003 on feeds with past; refuted if <= +0.0003
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_past.log & goto :eof)
if not exist D:\avitoTech\feats\past_nn\DONE (echo past not ready >> runs_far_past.log & goto :eof)
if not exist runs\far_past\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_past --aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --past --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 >> runs_far_past.log 2>&1
)
if exist runs\far_past\submission.parquet echo done > tasks\070d_far_past.done
