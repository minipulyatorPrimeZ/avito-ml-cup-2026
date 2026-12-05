"""23.11: лестница масштаба на дальнем режиме (решение пользователя: решить, стоит ли арендовать мощности).
Опорные точки (6 эп., seed 21): far_imlp_e6 (d128) и far_d256_e6 (d256, --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000):
d256 − d128: Kt +0.00101 ± 0.00025 (4.1σ), val2 q>0.9 +0.0011 ± 0.0005, val +0.0003 ± 0.0008.
Новые точки: d384 (heads 12, pair-w 3, lr 3.3e-4, warmup 2500), d512 (heads 16, pair-w 4, lr 2.5e-4, warmup 3000) — голова внимания 32, lr ~ 1/ширина.
Каждая: обучение (повтор с --max-tokens 8000, затем 6000 при сбое) -> eval_val2 на val2 и val3. Порядок: после 098a_ (HL-1): 098aa < 098ab < 098b."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp")
LADDER = [("098aa", "far_d384_e6", "--d 384 --heads 12 --pair-w 3 --lr 3.3e-4 --warmup 2500"),
          ("098ab", "far_d512_e6", "--d 512 --heads 16 --pair-w 4 --lr 2.5e-4 --warmup 3000")]
for pre, run, extra in LADDER:
    log = f"runs_{run}.log"
    cmd = f"%PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {BASE} {extra}"
    L = ["@echo off",
         f"REM 23.11 scale ladder (far, 6 ep, seed 21): {run} {extra}; vs far_imlp_e6 (d128), far_d256_e6; judge j_far_trim.py (Kt) + val2 q>0.9 + far val",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  {cmd} >> {log} 2>&1",
         ")",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  echo retry with max-tokens 8000 >> {log}",
         f"  {cmd} --max-tokens 8000 >> {log} 2>&1",
         ")",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  echo retry with max-tokens 6000 >> {log}",
         f"  {cmd} --max-tokens 6000 >> {log} 2>&1",
         ")",
         rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred.parquet %PY% eval_val2.py runs\{run} >> {log} 2>&1",
         rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred_v3.parquet %PY% eval_val2.py runs\{run} --v2 D:\avitoTech\val3 --tag v3 >> {log} 2>&1",
         rf"if exist runs\{run}\val2_pred_v3.parquet echo done > tasks\{pre}_{run}.done",
         ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body) and not [c for c in body if ord(c) < 32 and c not in "\r\n"]
    assert "\n" not in body.replace(CRLF, "")
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p) and not os.path.exists(p + ".hold")
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(os.path.basename(p), "|", cmd[-150:])
