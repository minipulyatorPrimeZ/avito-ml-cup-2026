@echo off
REM === v6: honest OOF (early stopping on neighbour fold + refit). Resumable: re-run after power cut ===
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

if exist runs\cv6_distill\submission.parquet (echo [1/4] cv6_distill: already done) else (
  echo [1/4] LightGBM on val, honest OOF, 10 folds x 3 seeds
  %PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv6_distill --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv6_distill.log 2>&1
)
if exist runs\cb6\submission.parquet (echo [2/4] cb6: already done) else (
  echo [2/4] CatBoost on val, honest OOF, 10 folds
  %PY% 03_train.py cv --algo catboost --feats %F3% --data "%DATA%" --out runs\cb6 --folds 10 --lr 0.05 --depth 8 --l2 3 --rounds 3000 --early 200 > runs_cb6.log 2>&1
)
echo [3/4] blend: honest OOF models + train models
%PY% 04_blend.py --runs runs\tr_nopos,runs\tr2,runs\tr_add,runs\cv6_distill,runs\cb6 --data "%DATA%" --out runs\blend6 > runs_blend6.log 2>&1
echo [4/4] error analysis
%PY% 07_analyze.py --runs runs\cv5_distill,runs\cv6_distill,runs\cb6,runs\tr_nopos --feats %F2% --data "%DATA%" > runs_analyze6.log 2>&1

echo DONE. Send runs_cv6_distill.log runs_cb6.log runs_blend6.log runs_analyze6.log
