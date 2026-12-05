@echo off
REM 08.11 near long run with covis (16_covis.py, item-item co-visitation): 8 epochs, istat + EMA + covis, seed 16,
REM WITHOUT the 32 feature files (its OOF score can feed a stack v3). Compare with e8b (0.38491) / e8c (0.38457).
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e8.log & goto :eof)
if not exist runs\nn_cv_e8\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e8 --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 16 --ema 0.999 --istat --covis --exclude-dir %FEATS%\train >> runs_nn_cv_e8.log 2>&1
)
if exist runs\nn_cv_e8\submission.parquet echo done > tasks\024c_nn_cv_e8.done
