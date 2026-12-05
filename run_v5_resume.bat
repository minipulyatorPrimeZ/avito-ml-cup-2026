@echo off
REM === v5 with resume: finished steps are skipped. Safe to re-run after a power cut ===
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
set PIP_CACHE_DIR=D:\avitoTech\pip_cache
%PY% -c "import catboost, pandas" 2>nul || %PY% -m pip install -q catboost pandas

if exist runs\tr_nopos\submission.parquet (echo [1/10] tr_nopos: already done) else (
  echo [1/10] A: train without pos
  %PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr_nopos --no-pos > runs_tr_nopos.log 2>&1
)
if exist runs\tr_add\submission.parquet (echo [2/10] tr_add: already done) else (
  echo [2/10] B: additive position bias
  %PY% 03_train.py additive --feats %F2% --data "%DATA%" --out runs\tr_add --backfit 2 > runs_tr_add.log 2>&1
)
if exist %FEATS%\distill\metrics.json (echo [3/10] distill: already done) else (
  echo [3/10] C: distill production ranker
  %PY% 05_distill.py --feats %F2% --out %FEATS%\distill > runs_distill.log 2>&1
)
if exist runs\cv3_slow\submission.parquet (echo [4/10] cv3_slow: already done) else (
  echo [4/10] cv3_slow
  %PY% 03_train.py cv --feats %F2% --data "%DATA%" --out runs\cv3_slow --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv3_slow.log 2>&1
)
if exist runs\cv5_distill\submission.parquet (echo [5/10] cv5_distill: already done) else (
  echo [5/10] cv5_distill
  %PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv5_distill --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv5_distill.log 2>&1
)
if exist runs\cb_cv\submission.parquet (echo [6/10] cb_cv: already done) else (
  echo [6/10] CatBoost YetiRank GPU
  %PY% 03_train.py cv --algo catboost --feats %F3% --data "%DATA%" --out runs\cb_cv --folds 10 --lr 0.05 --depth 8 --l2 3 --rounds 3000 --early 200 > runs_cb_cv.log 2>&1
)
if exist runs\mix1\submission.parquet (echo [7/10] mix1: already done) else (
  echo [7/10] mix: train + val folds
  %PY% 03_train.py cv --with-train --feats %F3% --data "%DATA%" --out runs\mix1 --neg-frac 0.5 --val-weight 10 > runs_mix1.log 2>&1
)
if exist runs\cv3_reg\submission.parquet (echo [8/10] cv3_reg: already done) else (
  echo [8/10] val only, strong regularization
  %PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv3_reg --folds 10 --seeds 3 --lr 0.01 --leaves 15 --min-leaf 300 --ff 0.5 --l2 30 > runs_cv3_reg.log 2>&1
)
echo [9/10] blend
%PY% 04_blend.py --runs runs\tr2,runs\tr_nopos,runs\tr_add,runs\cv3_slow,runs\cv5_distill,runs\cb_cv,runs\mix1,runs\cv3_reg --data "%DATA%" --out runs\blend5 > runs_blend5.log 2>&1
echo [10/10] error analysis
%PY% 07_analyze.py --runs runs\cv3_slow,runs\cv5_distill,runs\cb_cv,runs\mix1,runs\tr2,runs\tr_add --feats %F2% --data "%DATA%" > runs_analyze.log 2>&1

echo DONE. Send runs_*.log files
