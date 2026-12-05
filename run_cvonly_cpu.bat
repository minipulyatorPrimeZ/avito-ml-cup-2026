@echo off
REM 09.11 pure GBDT with covis and WITHOUT any network OOF score: a decorrelated member for blending with networks. Resumable.
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set FG=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\covis
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if exist runs\tr_cvonly\submission.parquet (echo tr_cvonly: already done) else (
  %PY% 03_train.py train --feats %FG% --data "%DATA%" --out runs\tr_cvonly --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --ff 0.5 --early 200 --threads 4 --drop "pop_hist,pop_cand,pop_cand_rk" > runs_tr_cvonly.log 2>&1
)
echo DONE
