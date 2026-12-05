T = r'''@echo off
REM 12.11 pair 8+4 far 3 ep + --cpop (period popularity among OTHER users' feeds: ch = users with item in history, cc = feeds with item as candidate; train rows look only at other-parity users within d+-1, no self-leak; val/test: all other feeds of the period). Honest post-hoc check (correction fit on train random feeds only, applied to val): -0.0001 +- 0.0003, last-feed-only -0.0002. Prediction for in-net: ~0 (+-0.0008). Refuted (gain >= +0.001 on far val AND val2 q>0.9) would mean the net extracts interactions post-hoc cannot. Base far_ptc12
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_pcp12.log & goto :eof)
if not exist runs\far_pcp12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_pcp12 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --cpop >> runs_far_pcp12.log 2>&1
)
if exist runs\far_pcp12\submission.parquet echo done > tasks\0615f_far_pcp12.done
'''
open(r"D:\avitoTech\competition\tasks\0615f_far_pcp12.bat", "w", newline="\r\n", encoding="ascii").write(T)
print("ok")
