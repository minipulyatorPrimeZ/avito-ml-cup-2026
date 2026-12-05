"""16.11: страховка по потоку признаков будущего — ближняя pair, обученная на потоке ВСЕХ лент train (feats\\lead).
Паблик: eq_far_lead2 (поток всех лент) 0.38236 > eq_far_leadr2 (поток случайных лент) 0.38137, хотя val (окно 96 ч и «свой день») и val2 — в пользу случайных.
Финальный кандидат с каналом — смесь сетей с обоими потоками. Ставится после 088a (dir /on: 088a_ < 088b_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
          r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead")
nm, run = "088b_nn_pair12_leada_s51", "nn_pair12_leada_s51"
needs = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead\DONE"]
flags = f"--epochs 8 --seed 51 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4"
lines = ["@echo off", "REM 16.11 near pair 8+4 + tower + lead trained on ALL-feed stream (hedge; public favoured it over random-feed stream), 8 ep (~2.5 h)"]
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
