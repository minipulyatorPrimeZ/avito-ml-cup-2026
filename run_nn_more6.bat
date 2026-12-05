@echo off
REM === Long run: 8 epochs (1->3 epochs +0.0044, 3->5 +0.0025). Flags = winners of the quick tests. Resumable ===
REM EXTRA is filled in after the quick tests (istat / catf / bias-mlp); empty = plain nn_aux settings
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set EXTRA=
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

if exist runs\nn_aux_e8\submission.parquet (echo nn_aux_e8: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8 --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 12 %EXTRA% >> runs_nn_aux_e8.log 2>&1
)
echo DONE
