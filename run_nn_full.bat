@echo off
REM === Neural ranker on FULL train (512 files), 1 epoch. Resumable: re-run after power cut ===
REM nn_quick (1/16 train): ~20 it/s, 1.7 GB VRAM -> full train ~25-30 min per run (default size).
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

REM 1) default size (d128, 2 layers): does 16x more data help?  ~30 min
if exist runs\nn_full\submission.parquet (echo nn_full: already done) else (
  echo nn_full: training, see runs_nn_full.log
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_full >> runs_nn_full.log 2>&1
)
REM 2) bigger model (d256, 3 layers); VRAM has a lot of headroom.  ~1-1.5 h
if exist runs\nn_full_big\submission.parquet (echo nn_full_big: already done) else (
  echo nn_full_big: training, see runs_nn_full_big.log
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_full_big --d 256 --layers 3 --heads 8 >> runs_nn_full_big.log 2>&1
)
echo blend with best boosting models
%PY% 04_blend.py --runs runs\tr_nopos,runs\tr2,runs\tr_add,runs\cv6_distill,runs\cb6,runs\nn_full,runs\nn_full_big --data "%DATA%" --out runs\blend8 > runs_blend8.log 2>&1
echo DONE. Send runs_nn_full.log, runs_nn_full_big.log and runs_blend8.log
