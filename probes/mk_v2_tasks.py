T = r'''@echo off
REM {c}
if not exist D:\avitoTech\val2\DONE (echo val2 not ready >> runs_val2_eval_console.log & goto :eof)
%PY% eval_val2_all.py >> runs_val2_eval_console.log 2>&1
if not errorlevel 1 echo done > tasks\{t}.done
'''
for t, c in [
    ("0605d_val2_eval", "11.11 val2 = 60485 random-order train feeds of days 11-13 (21_val2.py), unseen by far nets (--day-max 8). Evaluate every far run that has no val2_pred.parquet yet (GPU, ~20 min for ~40 runs). Lines go to runs_val2_eval.log; paired comparisons: paired_v2.py"),
    ("0606b_val2_eval", "11.11 val2 evaluation of far runs finished after 0605d (far_pw12)"),
]:
    open(rf"D:\avitoTech\competition\tasks\{t}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, t=t))
    print("ok", t)
