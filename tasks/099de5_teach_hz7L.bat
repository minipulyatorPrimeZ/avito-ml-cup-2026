@echo off
REM 02.12 logit-pooled teacher of 7 hz nets (27_teacher.py --pool logit), fixed lead window
if not exist D:\avitoTech\feats\teach_hz7L\DONE %PY% 27_teacher.py --runs runs\nn_hz_lead_e10_s86,runs\nn_hz_lead_e10_s87,runs\nn_hz_lead_all_e10_s88,runs\nn_hz_lead_e12_s89,runs\nn_hz_lead_all_e12_s90,runs\nn_hz_lead_all_e12_s91,runs\nn_hz_lead_all_e12_s92 --out D:\avitoTech\feats\teach_hz7L --pool logit --lead-fixwin >> runs_teach_hz7L.log 2>&1
if exist D:\avitoTech\feats\teach_hz7L\DONE echo done > tasks\099de5_teach_hz7L.done
