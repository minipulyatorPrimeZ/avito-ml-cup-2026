@echo off
REM 15.11 distillation student (--distill 1.0, soft target = 3-seed far ensemble, plus hard labels). Hypothesis: dense soft target over all
REM candidates adds training signal (Fable A: bottleneck = signal volume). Base: far_f32 seeds mean 0.38579, teacher ensemble 0.38659.
REM Copying the teacher gives ~+0.0005..0.0008; dense-signal effect >= +0.0015 on mean of 2 seeds. Refuted if mean <= +0.0005.
if not exist D:\avitoTech\feats\teach_far\DONE (echo teacher not ready >> runs_far_kd.log & goto :eof)
if not exist runs\far_kd\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_kd --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --seed 21 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_far >> runs_far_kd.log 2>&1
)
if exist runs\far_kd\submission.parquet echo done > tasks\082_far_kd.done
