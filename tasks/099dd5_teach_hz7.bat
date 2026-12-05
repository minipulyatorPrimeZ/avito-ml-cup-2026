@echo off
REM 02.12 teacher = 7 hz nets with channel, fixed lead window by feed hash
if not exist D:\avitoTech\feats\teach_hz7\DONE %PY% 27_teacher.py --runs runs\nn_hz_lead_e10_s86,runs\nn_hz_lead_e10_s87,runs\nn_hz_lead_all_e10_s88,runs\nn_hz_lead_e12_s89,runs\nn_hz_lead_all_e12_s90,runs\nn_hz_lead_all_e12_s91,runs\nn_hz_lead_all_e12_s92 --out D:\avitoTech\feats\teach_hz7 --lead-fixwin >> runs_teach_hz7.log 2>&1
if exist D:\avitoTech\feats\teach_hz7\DONE echo done > tasks\099dd5_teach_hz7.done
