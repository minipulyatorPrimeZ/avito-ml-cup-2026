@echo off
REM 16.11 near pair 8+4 + tower + lead trained on ALL-feed stream (hedge; public favoured it over random-feed stream), 8 ep (~2.5 h)
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_leada_s51.log & goto :eof)
if not exist D:\avitoTech\feats\lead\DONE (echo features not ready >> runs_nn_pair12_leada_s51.log & goto :eof)
if not exist runs\nn_pair12_leada_s51\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_leada_s51 --epochs 8 --seed 51 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_leada_s51.log 2>&1
)
if exist runs\nn_pair12_leada_s51\submission.parquet echo done > tasks\088b_nn_pair12_leada_s51.done
