@echo off
REM === Fine-tune nn_full on val with honest OOF (10 folds by user). Resumable: re-run after power cut ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

REM 1) re-predict nn_full with fp32 head (no score ties), final weights
if exist runs\nn_full\repredicted.flag (echo nn_full: re-predict already done) else (
  %PY% nn_rank.py predict --data "%DATA%" --out runs\nn_full --ckpt last >> runs_nn_full_repredict.log 2>&1 && echo ok > runs\nn_full\repredicted.flag
)
REM 2) fine-tune on val: epochs chosen on neighbour fold, refit on 9 folds
if exist runs\nn_ft\submission.parquet (echo nn_ft: already done) else (
  %PY% nn_rank.py finetune --data "%DATA%" --init runs\nn_full --out runs\nn_ft --folds 10 --ft-epochs 8 --ft-lr 2e-4 >> runs_nn_ft.log 2>&1
)
echo DONE
