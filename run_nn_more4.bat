@echo off
REM === Hypothesis tests (1 epoch, seed 1, compare with nn_aux = 0.3722), then long runs. Resumable ===
REM nn_aux_ist:   + --istat     past train item/user stats (helps "novel category" items: AUC 0.57)     ~20 min
REM nn_aux_catf:  + --catf      explicit category shares (history / last 10 / feed clicks / feed)       ~20 min
REM nn_aux_bmlp:  + --bias-mlp  position bias depends on feed length and history length                 ~20 min
REM nn_aux_e3_ema:  exactly nn_aux_e3 (seed 6) + EMA 0.999 -> clean EMA effect                           ~55 min
REM nn_aux_deep_e3: decoder 3 layers, history encoder 2 layers, 3 epochs, EMA, seed 10                   ~80 min
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

REM nn_aux_rec6: + --recency-tau 6 (catalog drift: LGB on late train days 0.3684 vs early 0.3597)  ~20 min
if exist runs\nn_aux_rec6\submission.parquet (echo nn_aux_rec6: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_rec6 --aux-pos 0.3 --seed 1 --recency-tau 6 >> runs_nn_aux_rec6.log 2>&1
)
if exist runs\nn_aux_ist\submission.parquet (echo nn_aux_ist: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_ist --aux-pos 0.3 --seed 1 --istat >> runs_nn_aux_ist.log 2>&1
)
if exist runs\nn_aux_catf\submission.parquet (echo nn_aux_catf: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_catf --aux-pos 0.3 --seed 1 --catf >> runs_nn_aux_catf.log 2>&1
)
if exist runs\nn_aux_bmlp\submission.parquet (echo nn_aux_bmlp: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_bmlp --aux-pos 0.3 --seed 1 --bias-mlp >> runs_nn_aux_bmlp.log 2>&1
)
if exist runs\nn_aux_e3_ema\submission.parquet (echo nn_aux_e3_ema: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e3_ema --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 6 --ema 0.999 >> runs_nn_aux_e3_ema.log 2>&1
)
if exist runs\nn_aux_deep_e3\submission.parquet (echo nn_aux_deep_e3: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_deep_e3 --aux-pos 0.3 --layers 3 --hist-layers 2 --epochs 3 --eval-every 6000 --seed 10 --ema 0.999 >> runs_nn_aux_deep_e3.log 2>&1
)
echo DONE
