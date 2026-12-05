@echo off
REM === Avito ML Cup 2026: v5 experiments (includes v4). Edit paths below if needed ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F2=%FEATS%,%FEATS%\extra1
set F3=%FEATS%,%FEATS%\extra1,%FEATS%\distill

%PY% -m pip install -q catboost pandas

echo [1/10] A: train without pos
%PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr_nopos --no-pos > runs_tr_nopos.log 2>&1
echo [2/10] B: additive position bias
%PY% 03_train.py additive --feats %F2% --data "%DATA%" --out runs\tr_add --backfit 2 > runs_tr_add.log 2>&1
echo [3/10] C: distill production ranker
%PY% 05_distill.py --feats %F2% --out %FEATS%\distill > runs_distill.log 2>&1
echo [4/10] cv3_slow (val only, 10x3, baseline for distill)
%PY% 03_train.py cv --feats %F2% --data "%DATA%" --out runs\cv3_slow --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv3_slow.log 2>&1
echo [5/10] cv5_distill (same + distill features)
%PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv5_distill --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv5_distill.log 2>&1
echo [6/10] CatBoost YetiRank on GPU, val only
%PY% 03_train.py cv --algo catboost --feats %F3% --data "%DATA%" --out runs\cb_cv --folds 10 --lr 0.05 --depth 8 --l2 3 --rounds 3000 --early 200 > runs_cb_cv.log 2>&1
echo [7/10] mix: train + val folds
%PY% 03_train.py cv --with-train --feats %F3% --data "%DATA%" --out runs\mix1 --neg-frac 0.5 --val-weight 10 > runs_mix1.log 2>&1
echo [8/10] val only, strong regularization
%PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv3_reg --folds 10 --seeds 3 --lr 0.01 --leaves 15 --min-leaf 300 --ff 0.5 --l2 30 > runs_cv3_reg.log 2>&1
echo [9/10] blend
%PY% 04_blend.py --runs runs\tr2,runs\tr_nopos,runs\tr_add,runs\cv3_slow,runs\cv5_distill,runs\cb_cv,runs\mix1,runs\cv3_reg --data "%DATA%" --out runs\blend5 > runs_blend5.log 2>&1
echo [10/10] error analysis
%PY% 07_analyze.py --runs runs\cv3_slow,runs\cv5_distill,runs\cb_cv,runs\mix1,runs\tr2,runs\tr_add --feats %F2% --data "%DATA%" > runs_analyze.log 2>&1

echo DONE. Send runs_*.log files
