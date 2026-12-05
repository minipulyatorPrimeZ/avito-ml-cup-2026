@echo off
REM === Next NN variants (all with the aux prod-ranker head; 2 epochs beat 1). Resumable: re-run after power cut ===
REM nn_aux_nxt: + self-supervised next-event prediction (--aux-next 0.2), 2 epochs, seed 5   ~50 min
REM nn_aux_e3:  3 epochs, seed 6                                                              ~60 min
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

if exist runs\nn_aux_nxt\submission.parquet (echo nn_aux_nxt: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_nxt --aux-pos 0.3 --aux-next 0.2 --epochs 2 --eval-every 4000 --seed 5 >> runs_nn_aux_nxt.log 2>&1
)
if exist runs\nn_aux_e3\submission.parquet (echo nn_aux_e3: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e3 --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 6 >> runs_nn_aux_e3.log 2>&1
)
echo DONE
