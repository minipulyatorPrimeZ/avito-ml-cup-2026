@echo off
REM 14.11 Fable report A, H1: pseudo-feeds from feed clicks in the history (--aux-hist 0.5: anchor = event et=1 src=1 with >= 5 older events; positive h[k], history = older events without copies of the positive, negatives = 24 non-clicked own candidates + 24 other anchors; f/istat/covis/user zeroed, is_pseudo flag, candidates do not see each other). Mini-model on CPU: +0.0031 +- 0.0007 (2 seeds). Base far_f32 (0.38658, same seed 21; seeds 22/23 follow). Go to 6 epochs if >= +0.0005; confirm >= +0.0015 far val and >= +0.0010 val2 q>0.9 at 6 ep.
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_hist.log & goto :eof)
if not exist runs\far_hist\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hist --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --aux-hist 0.5 >> runs_far_hist.log 2>&1
)
if exist runs\far_hist\submission.parquet echo done > tasks\0735_far_hist.done
