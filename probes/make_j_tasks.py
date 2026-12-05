"""17.11 (отчёт Fable J, прогоны №1 и №2): ближние сети с каналом и башней — проверка настроек на судье K (база: pair s49_w48 / s52, трансформер s50_w48 / s54).
№1 pair 12 эпох (K на старой голове: +0.0006 / +0.0011 к 8 эп.); №2 трансформер dropout 0.05. Обе годятся в ансамбль как сиды с каналом.
Ставятся после 088d (dir /on: 088d_ < 088e_ < 088f_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
          r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd")
tasks = {
    "088e_nn_pair12_lead_e12_s55": ("nn_pair12_lead_e12_s55", [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"],
                                    f"--epochs 12 --seed 55 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4",
                                    "Fable J #1: near pair + tower + lead, 12 ep (~3.1 h); K criterion: mean >= +0.0006 vs s49_w48/s52"),
    "088f_nn_cv_lead_do05_s56": ("nn_cv_lead_do05_s56", [r"D:\avitoTech\feats\covis_nn\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"],
                                 f"--epochs 12 --seed 56 --dropout 0.05 {COMMON}",
                                 "Fable J #2: near transformer + tower + lead, dropout 0.05, 12 ep (~4-5 h); K criterion: mean >= +0.0006 vs s50_w48/s54"),
}
for nm, (run, needs, flags, why) in tasks.items():
    lines = ["@echo off", f"REM 17.11 {why}"]
    for nd in needs:
        lines.append(f"if not exist {nd} (echo features not ready >> runs_{run}.log & goto :eof)")
    lines += [
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {flags} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet echo done > tasks\\{nm}.done",
    ]
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print("записано", p)
