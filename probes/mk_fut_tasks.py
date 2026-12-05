P = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\fut\DONE (echo fut targets not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --aux-tau 3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-fut 0.3 --fut-col {col} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
H = "Hypothesis (privileged information, like the ranker head): a head trained to predict what the user looked at AFTER the feed (next train feed's history; candidates excluded; far mode: only successors within days 0-8) teaches the shared encoder the user's current intent; oracle on held-out train: +0.014 NDCG over the net (immediately after +0.020, later +0.007). Prediction: far val / val2 q>0.9 +0.001..+0.003 vs far_tau3 (0.38474). Refuted if <= +0.0005."
for t, n, col, c in [("0617a_far_fut", "far_fut", 0, "12.11 pair 8+4, tau 3, --aux-fut 0.3 on ALL post-feed events. " + H),
                     ("0617b_far_futl", "far_futl", 1, "12.11 same with LATE post-feed events only (5 earliest dropped: less 'browsed similar items after the click'). Compare with 0617a: if late ~ all, the gain is intent, not a copy of the click. " + H)]:
    open(rf"D:\avitoTech\competition\tasks\{t}.bat", "w", newline="\r\n", encoding="ascii").write(P.format(c=c, n=n, col=col, t=t))
    print("ok", t)
E = r'''@echo off
REM 12.11 val2 evaluation of far runs 0617a-b
if not exist D:\avitoTech\val2\DONE (echo val2 not ready >> runs_val2_eval_console.log & goto :eof)
%PY% eval_val2_all.py >> runs_val2_eval_console.log 2>&1
if not errorlevel 1 echo done > tasks\0617z_val2_eval.done
'''
open(r"D:\avitoTech\competition\tasks\0617z_val2_eval.bat", "w", newline="\r\n", encoding="ascii").write(E)
print("ok 0617z")
