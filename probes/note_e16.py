import os
T = r'''@echo off
REM 09.11 near model for the final ensemble: 12 epochs, istat+EMA+covis, history LayerNorm, seed 19, without the 32 feature files
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e12s2.log & goto :eof)
if not exist runs\nn_cv_e12s2\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e12s2 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 19 --ema 0.999 --istat --covis --hist-norm --exclude-dir %FEATS%\train >> runs_nn_cv_e12s2.log 2>&1
)
if exist runs\nn_cv_e12s2\submission.parquet echo done > tasks\038_nn_cv_e12s2.done
'''
open(r'tasks\038_nn_cv_e12s2.bat','w',newline='\r\n',encoding='ascii').write(T)
c='CLAUDE.md'
t=open(c,encoding='utf-8',newline='').read()
nl='\r\n' if '\r\n' in t else '\n'
anchor='Дальше по результатам (идеи, которые ближний val показать не мог)'
assert t.count(anchor)==1
new=("- **nn_cv_e16 (037, 09.11 08:06; 16 эп., `--hist-norm`, seed 18): ближний val 0.39006** (лучший шаг 280000; финал 0.38844, последние пять оценок падают: 0.3897, 0.3891, 0.3888, 0.3889, 0.3884). К nn_cv_e12 **+0.0002 ± 0.0009** (день 16 −0.0015, день 18 +0.0021), к nn_cv_e8 +0.0019 ± 0.0009 (−0.0004 / +0.0043). **Эпохи выбраны: насыщение около 12.** "
"Бленд e12+e16 к e16 +0.0007 ± 0.0006, к e8 +0.0025 ± 0.0008 (+0.0010 / +0.0042); файл `runs\eq_e12e16\submission_eq_e12e16.parquet` — чистые сети с covis, без стека. Стек к e16 +0.0014 ± 0.0006. Задача 038 nn_cv_e12s2 — ещё один сид для финального ансамбля."+nl+nl)
i=t.index(anchor)
t=t[:i]+new+t[i:]
open(c+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(c+'.tmp',c)
