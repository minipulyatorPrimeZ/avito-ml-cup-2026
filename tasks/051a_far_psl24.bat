@echo off
REM 11.11 far: pair network, events selected by a LEARNED similarity (cos(Ac,Ah)+category bonus, own aux loss); probe: learned metric ranks 0.3474 vs raw cos 0.3423, top-12 overlap 59%; baseline far_ptc24 0.3827, seed 21
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_psl24.log & goto :eof)
if not exist runs\far_psl24\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_psl24 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 16 --pair-last 8 --pair-sel learn >> runs_far_psl24.log 2>&1
)
if exist runs\far_psl24\submission.parquet echo done > tasks\051a_far_psl24.done
