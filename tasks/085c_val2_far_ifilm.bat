@echo off
REM 15.11 val2 for far_ifilm, far_ifilm_s22; own log
if not exist runs\far_ifilm_s22\submission.parquet (echo not ready >> runs_val2_far_ifilm.log & goto :eof)
if not exist runs\far_ifilm_s22\val2_pred.parquet (
  %PY% eval_val2_all.py --only far_ifilm,far_ifilm_s22 >> runs_val2_far_ifilm.log 2>&1
)
if exist runs\far_ifilm_s22\val2_pred.parquet echo done > tasks\085c_val2_far_ifilm.done
