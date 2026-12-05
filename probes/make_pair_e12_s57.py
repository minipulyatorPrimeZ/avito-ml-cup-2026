"""17.11: второй сид ближней pair с каналом на 12 эпохах (s55 на K: +0.0012 / +0.0016 к pair на 8 эп., замена в L4 +0.0003 ± 0.0001).
Для четвёрки с каналом из двух pair e12 + двух трансформеров. Ставится после 088f и до 088g (dir /on: 088f_ < 088fz < 088g_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
nm, run = "088fz_nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_s57"
flags = (r"--epochs 12 --seed 57 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
         r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4")
needs = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"]
lines = ["@echo off", "REM 17.11 near pair + tower + lead, 12 ep (~3.1 h), seed 57: second 12-epoch pair"]
for nd in needs:
    lines.append(f"if not exist {nd} (echo features not ready >> runs_{run}.log & goto :eof)")
lines += [f"if not exist runs\\{run}\\submission.parquet (",
          f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {flags} >> runs_{run}.log 2>&1",
          ")",
          f"if exist runs\\{run}\\submission.parquet echo done > tasks\\{nm}.done"]
txt = "\r\n".join(lines) + "\r\n"
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
p = os.path.join(T, nm + ".bat")
assert not os.path.exists(p), p
with open(p, "wb") as fh:
    fh.write(txt.encode("ascii"))
print("записано", p)
