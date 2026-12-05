"""16.11 вечер: второй сид ближней pair с каналом будущего (поток случайных лент, башня) — для ансамбля сетей с каналом и для судьи OOF (два сида вместо одного).
Ставится после 088aa (dir /on: 088aa < 088b_ (hold) < 088c_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
nm, run = "088c_nn_pair12_lead_s52", "nn_pair12_lead_s52"
flags = (r"--epochs 8 --seed 52 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
         r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4")
needs = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"]
lines = ["@echo off", "REM 16.11 near pair 8+4 + tower + lead (random-feed stream), seed 52, 8 ep (~2.5 h); second seed after s49"]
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
