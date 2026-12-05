@echo off
REM === Neural ranker, quick check: 1/16 of train, 1 epoch. Resumable: re-run after power cut ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

if exist runs\nn_quick\submission.parquet (echo nn_quick: already done) else (
  echo nn_quick: training, see runs_nn_quick.log
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_quick --train-every 16 --eval-every 500 >> runs_nn_quick.log 2>&1
)
echo blend with best boosting models
%PY% 04_blend.py --runs runs\tr_nopos,runs\tr2,runs\tr_add,runs\cv6_distill,runs\cb6,runs\nn_quick --data "%DATA%" --out runs\blend7 > runs_blend7.log 2>&1
echo DONE. Send runs_nn_quick.log and runs_blend7.log
