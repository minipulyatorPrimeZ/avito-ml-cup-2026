@echo off
REM 08.11 near long run with covis: 12 epochs, istat + EMA + covis, seed 17, WITHOUT the 32 feature files
REM (OOF for stack v4). Question: do epochs beyond 8 still help (compare with nn_cv_e8 0.38820 and far_e6 vs far_e3)?
REM Also a strong final-ensemble member. ~4.5 h on the RTX 3060.
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_nn_cv_e12.log & goto :eof)
if not exist runs\nn_cv_e12\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_cv_e12 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 17 --ema 0.999 --istat --covis --exclude-dir %FEATS%\train >> runs_nn_cv_e12.log 2>&1
)
if exist runs\nn_cv_e12\submission.parquet echo done > tasks\026_nn_cv_e12.done
