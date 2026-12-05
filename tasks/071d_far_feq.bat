@echo off
REM 14.11 Fable audit suspicion 5: batches are capped by max_tokens and the loss is a mean over feeds, so a feed's gradient weight is ~ its length (feeds <= 50 candidates: 52% of feeds, 26% of weight). Equal feed weight. Base far_tau3w1 0.38585. Sign unknown, +-0.001..0.003; look by feed-length buckets
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_feq.log & goto :eof)
if not exist runs\far_feq\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_feq --aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3 --feed-eq 130 >> runs_far_feq.log 2>&1
)
if exist runs\far_feq\submission.parquet echo done > tasks\071d_far_feq.done
