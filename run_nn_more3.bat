@echo off
REM === More epochs (1: 0.3722, 2: 0.3754, 3: 0.3766) and a wider net for ensemble diversity. Resumable ===
REM nn_aux_e5:     aux 0.3, 5 epochs, seed 7                                         ~95 min
REM nn_aux_big_e2: d256 2 layers 8 heads, lr 4e-4, warmup 2000, 2 epochs, seed 8    ~90 min
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

if exist runs\nn_aux_e5\submission.parquet (echo nn_aux_e5: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e5 --aux-pos 0.3 --epochs 5 --eval-every 10000 --seed 7 >> runs_nn_aux_e5.log 2>&1
)
if exist runs\nn_aux_big_e2\submission.parquet (echo nn_aux_big_e2: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_big_e2 --aux-pos 0.3 --d 256 --layers 2 --heads 8 --lr 4e-4 --warmup 2000 --epochs 2 --eval-every 4000 --seed 8 >> runs_nn_aux_big_e2.log 2>&1
)
echo DONE
