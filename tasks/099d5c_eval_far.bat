@echo off
REM 25.11 val2/val3 predictions for far_muon_fix_e6 and far_hz_e6
if exist runs\far_muon_fix_e6\submission.parquet if not exist runs\far_muon_fix_e6\val2_pred.parquet %PY% eval_val2.py runs\far_muon_fix_e6 >> runs_far_muon_fix_e6.log 2>&1
if exist runs\far_muon_fix_e6\submission.parquet if not exist runs\far_muon_fix_e6\val2_pred_v3.parquet %PY% eval_val2.py runs\far_muon_fix_e6 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_muon_fix_e6.log 2>&1
if exist runs\far_hz_e6\submission.parquet if not exist runs\far_hz_e6\val2_pred.parquet %PY% eval_val2.py runs\far_hz_e6 >> runs_far_hz_e6.log 2>&1
if exist runs\far_hz_e6\submission.parquet if not exist runs\far_hz_e6\val2_pred_v3.parquet %PY% eval_val2.py runs\far_hz_e6 --v2 D:\avitoTech\val3 --tag v3 >> runs_far_hz_e6.log 2>&1
if exist runs\far_muon_fix_e6\val2_pred_v3.parquet echo done > tasks\099d5c_eval_far.done
