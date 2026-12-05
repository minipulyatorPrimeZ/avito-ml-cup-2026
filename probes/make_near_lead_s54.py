"""16.11 (отчёт Fable G, п. 1): второй трансформер с каналом будущего (поток случайных лент, башня), seed 54 — для ансамбля целиком из сетей с каналом
(2 pair: s49, s52 + 2 трансформера: s50, s54). Ставится после 088c (dir /on: 088c_ < 088d_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
nm, run = "088d_nn_cv_lead_s54", "nn_cv_lead_s54"
flags = (r"--epochs 12 --seed 54 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
         r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd")
needs = [r"D:\avitoTech\feats\covis_nn\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"]
lines = ["@echo off", "REM 16.11 near transformer + tower + lead (random-feed stream), seed 54, 12 ep (~5 h); second transformer for the all-lead ensemble"]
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
