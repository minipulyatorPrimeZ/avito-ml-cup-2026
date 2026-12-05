@echo off
REM 15.11 near pair 8+4 with item tower, 8 ep (~2.5 h), second seed. First seeds: pair s45 0.39286, transformer s46 0.39209; ensemble with towers x2 + 2 stack5 val 0.39477
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_nn_pair12_imlp_s47.log & goto :eof)
if not exist runs\nn_pair12_imlp_s47\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_imlp_s47 --epochs 8 --seed 47 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_imlp_s47.log 2>&1
)
if exist runs\nn_pair12_imlp_s47\submission.parquet echo done > tasks\087_nn_pair12_imlp_s47.done
