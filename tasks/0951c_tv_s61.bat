@echo off
REM 22.11 public sprint: fine-tune nn_pair12_lead_e12_all_s61 1/4 epoch (with val feeds x10), predict last
if not exist runs\nn_pair12_lead_e12_all_s61\model.pt (echo base not ready >> runs_nn_pair12_lead_e12_all_s61_tv.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_all_s61_tv\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_all_s61_tv --init-from runs\nn_pair12_lead_e12_all_s61 --init-from-ckpt best --epochs 1 --train-every 4 --lr 2e-4 --warmup 300 --eval-every 100000 --ckpt last --train-val 10 --seed 1061 --aux-pos 1.0 --aux-tau 3 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_all_s61_tv.log 2>&1
)
if exist runs\nn_pair12_lead_e12_all_s61_tv\submission.parquet echo done > tasks\0951c_tv_s61.done
