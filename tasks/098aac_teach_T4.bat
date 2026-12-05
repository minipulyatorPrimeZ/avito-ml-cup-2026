@echo off
REM 23.11 H25 teacher T4 (s45, s47 pair; s46, s48 trans; no channel) on all train files
if not exist D:\avitoTech\feats\teach_T4\DONE (
  %PY% 27_teacher.py --runs runs\nn_pair12_imlp_s45,runs\nn_pair12_imlp_s47,runs\nn_cv_imlp_s46,runs\nn_cv_imlp_s48 --out D:\avitoTech\feats\teach_T4 >> runs_teach_T4.log 2>&1
)
if exist D:\avitoTech\feats\teach_T4\DONE echo done > tasks\098aac_teach_T4.done
