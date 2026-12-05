@echo off
REM 15.11 val2 for far_imlp_s22 (0809 failed: its stdout and the script both appended runs_val2_eval.log)
if not exist runs\far_imlp_s22\val2_pred.parquet (
  %PY% eval_val2_all.py --only far_imlp_s22 >> runs_val2_imlp.log 2>&1
)
if exist runs\far_imlp_s22\val2_pred.parquet echo done > tasks\081a_val2_imlp22.done
