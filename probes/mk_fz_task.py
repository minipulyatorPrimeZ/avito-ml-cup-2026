T = r'''@echo off
REM 12.11 pair 8+4 far 3 ep with --xf --xf-mode fz (within-feed z-scores of f1..f5 as extra candidate inputs). Hypothesis from infomap.py: pair relies on f1/f2 much less than the transformer (permutation loss f1 -0.0072 vs -0.0103, f2 -0.0004 vs -0.0029), i.e. its single candidate-context layer under-uses within-feed relative f. Prediction: val2 q>0.9 +0.0005..+0.0015 to far_ptc12 and larger f2 dependence (infomap). Refutation: no gain -> pair already gets the relative f it needs. Base far_ptc12 (val2 0.33834)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pfz12.log & goto :eof)
if not exist runs\far_pfz12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pfz12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --xf --xf-mode fz >> runs_far_pfz12.log 2>&1
)
if exist runs\far_pfz12\submission.parquet echo done > tasks\0615e_far_pfz12.done
'''
open(r"D:\avitoTech\competition\tasks\0615e_far_pfz12.bat", "w", newline="\r\n", encoding="ascii").write(T)
print("ok")
