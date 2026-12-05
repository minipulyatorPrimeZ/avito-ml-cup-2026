@echo off
REM 23.11 H25 student: s45 recipe (pair + tower, no channel, 8 ep) + --distill 1.0 to teacher T4; vs s45, s47 by K and val
if not exist D:\avitoTech\feats\teach_T4\DONE (echo teacher not ready >> runs_nn_pair12_imlp_kd_s76.log & goto :eof)
if not exist runs\nn_pair12_imlp_kd_s76\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_imlp_kd_s76 --epochs 8 --seed 76 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --arch pair --pair-cv --pair-topk 8 --pair-last 4 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4 >> runs_nn_pair12_imlp_kd_s76.log 2>&1
)
if exist runs\nn_pair12_imlp_kd_s76\submission.parquet echo done > tasks\098aad_nn_pair12_imlp_kd_s76.done
