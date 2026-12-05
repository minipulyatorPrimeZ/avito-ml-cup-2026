@echo off
REM === v8: LightGBM on val (as cv6_distill) starting from a prior: init_score = z(nn_full) + z(tr_nopos)
REM     (both trained on train only). Trees learn a correction. Resumable ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F3=%FEATS%,%FEATS%\extra1,%FEATS%\distill
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if exist runs\cv8_prior\submission.parquet (echo cv8_prior: already done) else (
  %PY% 03_train.py cv --feats %F3% --data "%DATA%" --out runs\cv8_prior --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 --threads 8 --init-runs runs\nn_full,runs\tr_nopos --init-scale 1 >> runs_cv8_prior.log 2>&1
)
echo DONE
