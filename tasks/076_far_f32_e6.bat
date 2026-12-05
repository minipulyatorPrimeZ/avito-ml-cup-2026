@echo off
REM 14.11 reference far base at 6 epochs with the current config (fp32-sim, aux 1.0 tau 3, pair 8+4). Fable A: decisive tests must be at 6 epochs (3 epochs reward faster learning); old 6-ep references (far_ptc12_e6 0.3858) used the old ranker-head setting
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_far_f32_e6.log & goto :eof)
if not exist runs\far_f32_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_f32_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim >> runs_far_f32_e6.log 2>&1
)
if exist runs\far_f32_e6\submission.parquet echo done > tasks\076_far_f32_e6.done
