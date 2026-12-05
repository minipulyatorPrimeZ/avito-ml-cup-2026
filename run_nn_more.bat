@echo off
REM === More diverse NNs on full train, all with the auxiliary prod-ranker head (nn_aux: 0.3722 vs 0.3666 without).
REM Resumable: re-run after power cut ===
REM nn_aux1:    aux weight 1.0, seed 4                                                 ~20 min
REM nn_aux_e2:  aux 0.3, 2 epochs, seed 2                                              ~40 min
REM nn_aux_big: d256 2 layers 8 heads, lr 4e-4, warmup 2000 (lr 1e-3 collapsed), seed 3 ~45 min
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

if exist runs\nn_aux1\submission.parquet (echo nn_aux1: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux1 --aux-pos 1.0 --seed 4 >> runs_nn_aux1.log 2>&1
)
if exist runs\nn_aux_e2\submission.parquet (echo nn_aux_e2: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e2 --aux-pos 0.3 --epochs 2 --seed 2 --eval-every 4000 >> runs_nn_aux_e2.log 2>&1
)
if exist runs\nn_aux_big\submission.parquet (echo nn_aux_big: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_big --aux-pos 0.3 --d 256 --layers 2 --heads 8 --lr 4e-4 --warmup 2000 --seed 3 >> runs_nn_aux_big.log 2>&1
)
echo DONE
