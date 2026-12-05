@echo off
REM === NN with extra features (--xf: item popularity in split, in-feed z of f1..f5), full train. Resumable ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

REM d128, 1 epoch: compare with nn_full (0.3666) -> effect of --xf.  ~20 min
if exist runs\nn_xf\submission.parquet (echo nn_xf: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_xf --xf >> runs_nn_xf.log 2>&1
)
echo DONE
