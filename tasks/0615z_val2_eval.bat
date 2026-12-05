@echo off
REM 11.11 val2 evaluation of far runs 0615a-d
if not exist D:\avitoTech\val2\DONE (echo val2 not ready >> runs_val2_eval_console.log & goto :eof)
%PY% eval_val2_all.py >> runs_val2_eval_console.log 2>&1
if not errorlevel 1 echo done > tasks\0615z_val2_eval.done
