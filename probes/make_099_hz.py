"""25.11: задачи дальнего теста архитектуры hz (в стиле hivaze, свой код) и починки охлаждения WSD.
099d5a far_hz_e6: --arch hz d192 + --xcols + поиск 16 (covis первыми) + Muon lr 1e-3 WSD (охлаждение по шагам эпохи 1), 6 эп., s21.
099d5b far_muon_fix_e6: та же pair, что far_muon_lr1_e6 (0.38973), но с починенным охлаждением — база для hz и замер самой починки.
Обе — без канала и без дистилляции; судьи: j_far_trim.py (Kt), val2 q>0.9, дальний val. Порядок: 099d_ (идёт) < 099d5a < 099d5b < 099e2."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
FAR = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
       r"--hist-norm --item-mlp --fp32-sim --opt muon --sched wsd --wd 0.02 --warmup 500 --lr 1e-3")
for pre, run, extra, note in (
        ("099d5a", "far_hz_e6", "--arch hz --d 192 --heads 4 --xcols --pair-cv", "arch hz (hivaze-style, own code) d192 + xcols, far 6 ep; vs far_muon_fix_e6"),
        ("099d5b", "far_muon_fix_e6", "--arch pair --pair-cv --pair-topk 8 --pair-last 4", "far pair Muon with fixed WSD cooldown; vs far_muon_lr1_e6")):
    L = ["@echo off", f"REM 25.11 {note}", rf"if not exist runs\{run}\submission.parquet (",
         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {FAR} {extra} >> runs_{run}.log 2>&1', ")",
         rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done", ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body)
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p)
    open(p + ".tmp", "wb").write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(os.path.basename(p))
