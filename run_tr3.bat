@echo off
REM === Train-only LightGBM variants to complement the NN (CPU, 8 threads; GPU is busy). Resumable ===
REM tr3_nopos: as tr_nopos + distill feature prod_pred (F3)
REM tr_slow:   as tr_nopos, lr 0.02, 31 leaves, min-leaf 500 (more regularized -> better transfer to another period?)
REM tr_xendcg: as tr_nopos, objective rank_xendcg (diversity)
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

if exist runs\tr3_nopos\submission.parquet (echo tr3_nopos: already done) else (
  %PY% 03_train.py train --feats %F3% --data "%DATA%" --out runs\tr3_nopos --no-pos --threads 8 > runs_tr3_nopos.log 2>&1
)
if exist runs\tr_slow\submission.parquet (echo tr_slow: already done) else (
  %PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr_slow --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --early 200 --threads 8 > runs_tr_slow.log 2>&1
)
if exist runs\tr_xendcg\submission.parquet (echo tr_xendcg: already done) else (
  %PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr_xendcg --no-pos --objective rank_xendcg --threads 8 > runs_tr_xendcg.log 2>&1
)
echo DONE
