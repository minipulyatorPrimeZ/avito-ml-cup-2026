@echo off
REM long run 2: 8 epochs WITHOUT the 32 feature files (OOF score for stack2), EMA, seed 13; flags from pick_flags2/3
set EXTRA2=--istat
for /f "delims=" %%F in ('%PY% pick_flags2.py 2^>^> runs_pick_flags.log') do set EXTRA2=%%F
set ARCH=
for /f "delims=" %%F in ('%PY% pick_flags3.py 2^>^> runs_pick_flags.log') do set ARCH=%%F
echo flags for nn_aux_e8b: [%EXTRA2% %ARCH%] >> runs_pick_flags.log
if not exist runs\nn_aux_e8b\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8b --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 13 --ema 0.999 --exclude-dir %FEATS%\train %EXTRA2% %ARCH% >> runs_nn_aux_e8b.log 2>&1
)
if exist runs\nn_aux_e8b\submission.parquet echo done > tasks\010_nn_aux_e8b.done
