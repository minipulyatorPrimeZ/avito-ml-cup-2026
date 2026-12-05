"""25.11: ещё члены нового рецепта (канал + Muon lr 1e-3 + WSD + distill T4): pair 16 эп. s81, трансформер s82, pair d192 s83."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train "
        r"--lead --lead-dir D:\avitoTech\feats\lead_rnd --opt muon --sched wsd --lr 1e-3 --wd 0.02 --distill 1.0 --distill-dir D:\avitoTech\feats\teach_T4")
PAIR = "--arch pair --pair-cv --pair-topk 8 --pair-last 4"
for pre, run, extra in (("099c", "nn_pair12_lead_mkd_e16_s81", f"--epochs 16 --seed 81 {PAIR}"),
                        ("099d", "nn_cv_lead_mkd_s82", "--epochs 12 --seed 82"),
                        ("099e", "nn_pair12_lead_mkd_d192_s83", f"--epochs 12 --seed 83 {PAIR} --d 192 --heads 6")):
    L = ["@echo off", "REM 25.11 new member recipe: channel + Muon lr 1e-3 + WSD + distill T4",
         rf"if not exist runs\{run}\submission.parquet (",
         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {extra} {BASE} >> runs_{run}.log 2>&1',
         ")",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  echo retry with max-tokens 8000 >> runs_{run}.log",
         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {extra} {BASE} --max-tokens 8000 >> runs_{run}.log 2>&1',
         ")",
         rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done", ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body)
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p)
    open(p + ".tmp", "wb").write(body.encode("ascii")); os.replace(p + ".tmp", p)
    print(os.path.basename(p))
