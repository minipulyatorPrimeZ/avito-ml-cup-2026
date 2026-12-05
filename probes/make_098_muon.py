"""23.11 H24: Muon + WSD (идея из описания решения hivaze, код свой) на дальнем режиме 6 эп., pair, seed 21 — против far_imlp_e6 (AdamW cosine lr 1e-3, EMA 0.999).
098aaa far_muon_e6 (lr 2e-3), 098aab far_muon_lr1_e6 (lr 1e-3); wd 0.02, warmup 500, охлаждение 20%, EMA 0.999 оставлена (у hivaze EMA нейтральна).
Порядок: после 098aa (d384, идёт): 098aa < 098aaa < 098aab < 098ab(.hold) < 098ac."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --opt muon --sched wsd --wd 0.02 --warmup 500")
for pre, run, lr in (("098aaa", "far_muon_e6", "2e-3"), ("098aab", "far_muon_lr1_e6", "1e-3")):
    log = f"runs_{run}.log"
    cmd = f"%PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {BASE} --lr {lr}"
    L = ["@echo off",
         f"REM 23.11 H24 Muon + WSD, far 6 ep, pair, seed 21, lr {lr}; vs far_imlp_e6; judge j_far_trim.py (Kt) + val2 q>0.9 + far val",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  {cmd} >> {log} 2>&1",
         ")",
         rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred.parquet %PY% eval_val2.py runs\{run} >> {log} 2>&1",
         rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred_v3.parquet %PY% eval_val2.py runs\{run} --v2 D:\avitoTech\val3 --tag v3 >> {log} 2>&1",
         rf"if exist runs\{run}\val2_pred_v3.parquet echo done > tasks\{pre}_{run}.done",
         ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body) and not [c for c in body if ord(c) < 32 and c not in "\r\n"]
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p)
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(os.path.basename(p), "|", cmd[-120:])
