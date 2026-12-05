@echo off
REM === Avito ML Cup 2026: v3 experiments. Edit paths below if needed ===
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F2=%FEATS%,%FEATS%\extra1

%PY% 02b_extra.py --data "%DATA%" --feats %FEATS% || exit /b 1

%PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr2         > runs_tr2.log 2>&1
%PY% 03_train.py train --feats %F2% --data "%DATA%" --out runs\tr2_ips --ips 0.5 > runs_tr2_ips.log 2>&1
%PY% 03_train.py cv    --feats %F2% --data "%DATA%" --out runs\cv2          > runs_cv2.log 2>&1
%PY% 03_train.py cv    --feats %F2% --data "%DATA%" --out runs\cv2_slow --lr 0.02 --leaves 31 --min-leaf 100 > runs_cv2_slow.log 2>&1
%PY% 03_train.py cv    --feats %F2% --data "%DATA%" --out runs\st2 --stage1 runs\tr2\model.txt > runs_st2.log 2>&1
%PY% 04_blend.py --runs runs\tr2,runs\tr2_ips,runs\cv2,runs\cv2_slow,runs\st2 --data "%DATA%" --out runs\blend2 > runs_blend2.log 2>&1

echo DONE. Send runs_*.log files
