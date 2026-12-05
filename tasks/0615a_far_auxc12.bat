@echo off
REM 11.11 aux head not trained on randomized train feeds (weight 1-q): their order carries no ranker signal, so the aux target there is noise. Expect +0.0002..+0.0005. Base far_ptc12 (val 0.38368, val2 0.33834; val2 seed noise of a paired difference +-0.0003). Judge on val2 (paired_v2.py) and far val
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_auxc12.log & goto :eof)
if not exist runs\far_auxc12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_auxc12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-clean >> runs_far_auxc12.log 2>&1
)
if exist runs\far_auxc12\submission.parquet echo done > tasks\0615a_far_auxc12.done
