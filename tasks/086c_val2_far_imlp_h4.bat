@echo off
REM 15.11 val2 for far_imlp_h4, far_imlp_h4_s22; own log
if not exist runs\far_imlp_h4_s22\submission.parquet (echo not ready >> runs_val2_far_imlp_h4.log & goto :eof)
if not exist runs\far_imlp_h4_s22\val2_pred.parquet (
  %PY% eval_val2_all.py --only far_imlp_h4,far_imlp_h4_s22 >> runs_val2_far_imlp_h4.log 2>&1
)
if exist runs\far_imlp_h4_s22\val2_pred.parquet echo done > tasks\086c_val2_far_imlp_h4.done
