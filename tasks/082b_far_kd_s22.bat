@echo off
REM 15.11 distillation student (--distill 1.0, soft target = 3-seed far ensemble, plus hard labels). Hypothesis: dense soft target over all
REM candidates adds training signal (Fable A: bottleneck = signal volume). Base: far_f32 seeds mean 0.38579, teacher ensemble 0.38659.
REM Copying the teacher gives ~+0.0005..0.0008; dense-signal effect >= +0.0015 on mean of 2 seeds. Refuted if mean <= +0.0005.
if not exist D:\avitoTech\feats\teach_far\DONE (echo teacher not ready >> runs_far_kd_s22.log & goto :eof)
if not exist runs\far_kd_s22\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_kd_s22 --aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --seed 22 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_far >> runs_far_kd_s22.log 2>&1
)
if exist runs\far_kd_s22\submission.parquet echo done > tasks\082b_far_kd_s22.done
