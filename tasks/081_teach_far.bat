@echo off
REM 15.11 distillation teacher: z-sum of far_f32 s21/s22/s23 (rel, in-sample) for every train candidate of days 0-8 -> feats\teach_far
if not exist D:\avitoTech\feats\teach_far\DONE (
  %PY% 27_teacher.py --runs runs\far_f32,runs\far_f32_s22,runs\far_f32_s23 --out D:\avitoTech\feats\teach_far --day-max 8 >> runs_teach_far.log 2>&1
)
if exist D:\avitoTech\feats\teach_far\DONE echo done > tasks\081_teach_far.done
