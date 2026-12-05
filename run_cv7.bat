@echo off
REM === v7: LightGBM on val (as cv6_distill) + score of nn_full (trained on train only) as a feature. Resumable ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F4=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_full
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if exist runs\cv7_nn\submission.parquet (echo cv7_nn: already done) else (
  %PY% 03_train.py cv --feats %F4% --data "%DATA%" --out runs\cv7_nn --folds 10 --seeds 3 --lr 0.02 --leaves 31 --min-leaf 100 --threads 8 >> runs_cv7_nn.log 2>&1
)
echo DONE
