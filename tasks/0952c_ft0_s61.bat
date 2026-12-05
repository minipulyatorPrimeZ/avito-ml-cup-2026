@echo off
REM 22.11 public sprint: fine-tune nn_pair12_lead_e12_all_s61 1/4 epoch (control, no val), predict last
if not exist runs\nn_pair12_lead_e12_all_s61\model.pt (echo base not ready >> runs_nn_pair12_lead_e12_all_s61_ft0.log & goto :eof)
if not exist runs\nn_pair12_lead_e12_all_s61_ft0\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_pair12_lead_e12_all_s61_ft0 --init-from runs\nn_pair12_lead_e12_all_s61 --init-from-ckpt best --epochs 1 --train-every 4 --lr 2e-4 --warmup 300 --eval-every 100000 --ckpt last --seed 1061 --aux-pos 1.0 --aux-tau 3 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4 >> runs_nn_pair12_lead_e12_all_s61_ft0.log 2>&1
)
if exist runs\nn_pair12_lead_e12_all_s61_ft0\submission.parquet echo done > tasks\0952c_ft0_s61.done
