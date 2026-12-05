@echo off
REM === Train-only LightGBM with recency weights (catalog drift). Resumable ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F2=%FEATS%,%FEATS%\extra1
set F3=%FEATS%,%FEATS%\extra1,%FEATS%\distill
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if exist runs\tr_rec6\submission.parquet (echo tr_rec6: already done) else (
  %PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr_rec6 --no-pos --recency-tau 6 --threads 8 > runs_tr_rec6.log 2>&1
)
if exist runs\tr3_rec6\submission.parquet (echo tr3_rec6: already done) else (
  %PY% 03_train.py train --feats %F3% --data "%DATA%" --out runs\tr3_rec6 --no-pos --recency-tau 6 --threads 8 > runs_tr3_rec6.log 2>&1
)
echo DONE
