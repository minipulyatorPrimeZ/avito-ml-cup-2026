"""16.11: ближние сети с каналом будущего (--lead) и башней — члены финального кандидата «с каналом».
Паблик пары дальних блендов: eq_far_lead2 − eq_far_imlp2 = +0.0038. Поток признаков для обучения — аргумент: lead (все ленты train) или lead_rnd (случайные ленты, как test).
Ставятся первыми в очереди (dir /on: 088_ < 088a_). CRLF, ASCII, пути — raw-строки.
  python make_near_lead_tasks.py lead_rnd"""
import os
import sys

SUB = sys.argv[1]
assert SUB in ("lead", "lead_rnd"), SUB
T = r"D:\avitoTech\competition\tasks"
LD = os.path.join(r"D:\avitoTech\feats", SUB)
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
          r"--exclude-dir %FEATS%\train --lead --lead-dir " + LD)
NEED_LEAD = os.path.join(LD, "DONE")
tasks = {
    "088_nn_pair12_lead_s49": ("nn_pair12_lead_s49", [r"D:\avitoTech\feats\covis_pair\DONE", NEED_LEAD],
                               f"--epochs 8 --seed 49 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4",
                               "near pair 8+4 + tower + lead, 8 ep (~2.5 h)"),
    "088a_nn_cv_lead_s50": ("nn_cv_lead_s50", [r"D:\avitoTech\feats\covis_nn\DONE", NEED_LEAD],
                            f"--epochs 12 --seed 50 {COMMON}",
                            "near transformer + tower + lead, 12 ep (~4 h)"),
}
for nm, (run, needs, flags, why) in tasks.items():
    lines = ["@echo off", f"REM 16.11 {why}; lead stream {SUB}; far pair public: lead2 - imlp2 = +0.0038"]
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
