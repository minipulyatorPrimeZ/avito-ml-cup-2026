@echo off
REM 16.11 Fable E: far pair + tower + lead (random-feed stream), 6 ep; base far_imlp_e6 / _s22; judge J on val2 with lead caps
if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_far_leadr_e6.log & goto :eof)
if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> runs_far_leadr_e6.log & goto :eof)
if not exist D:\avitoTech\val2\lead_rnd\DONE (echo features not ready >> runs_far_leadr_e6.log & goto :eof)
if not exist runs\far_leadr_e6\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_leadr_e6 --aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead --lead-dir D:\avitoTech\feats\lead_rnd --seed 21 >> runs_far_leadr_e6.log 2>&1
)
if exist runs\far_leadr_e6\submission.parquet if not exist runs\far_leadr_e6\val2_pred_rnd.parquet %PY% eval_val2.py runs\far_leadr_e6 --lead-sub lead_rnd --tag rnd >> runs_far_leadr_e6.log 2>&1
if exist runs\far_leadr_e6\submission.parquet if not exist runs\far_leadr_e6\val2_pred_rnd_c0.parquet %PY% eval_val2.py runs\far_leadr_e6 --lead-sub lead_rnd --lead-cap 0 --tag rnd_c0 >> runs_far_leadr_e6.log 2>&1
if exist runs\far_leadr_e6\submission.parquet if not exist runs\far_leadr_e6\val2_pred_rnd_c1.parquet %PY% eval_val2.py runs\far_leadr_e6 --lead-sub lead_rnd --lead-cap 1 --tag rnd_c1 >> runs_far_leadr_e6.log 2>&1
if exist runs\far_leadr_e6\val2_pred_rnd_c1.parquet echo done > tasks\088aa_far_leadr_e6.done
