@echo off
REM 15.11 val2 for 6-epoch base and --item-mlp nets; own log
if not exist runs\far_imlp_e6_s22\submission.parquet (echo e6 not ready >> runs_val2_e6.log & goto :eof)
if not exist runs\far_imlp_e6_s22\val2_pred.parquet (
  %PY% eval_val2_all.py --only far_f32_e6,far_f32_e6_s22,far_imlp_e6,far_imlp_e6_s22 >> runs_val2_e6.log 2>&1
)
if exist runs\far_imlp_e6_s22\val2_pred.parquet echo done > tasks\084c_val2_e6.done
