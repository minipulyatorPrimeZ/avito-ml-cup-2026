@echo off
REM long run 3: 8 epochs on all train files, same flags as e8b, seed 14, EMA 0.999 (e8b with EMA 0.3849 vs e8 0.3832)
set EXTRA2=--istat
for /f "delims=" %%F in ('%PY% pick_flags2.py 2^>^> runs_pick_flags.log') do set EXTRA2=%%F
set ARCH=
for /f "delims=" %%F in ('%PY% pick_flags3.py 2^>^> runs_pick_flags.log') do set ARCH=%%F
echo flags for nn_aux_e8c: [%EXTRA2% %ARCH%] >> runs_pick_flags.log
if not exist runs\nn_aux_e8c\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8c --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 14 --ema 0.999 %EXTRA2% %ARCH% >> runs_nn_aux_e8c.log 2>&1
)
if exist runs\nn_aux_e8c\submission.parquet echo done > tasks\020_nn_aux_e8c.done
