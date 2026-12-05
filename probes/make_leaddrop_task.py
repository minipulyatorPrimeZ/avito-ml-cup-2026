"""17.11: трансформер с каналом и --lead-drop 0.3 (окно ленты = 0 с вероятностью 0.3 при обучении): вернуть честное качество в состоянии «будущих показов нет»
(s50_nofut к башням на K: −0.0005 / 0.0000, д11–13 −0.0012 / −0.0005), не потеряв канал. Критерий: на K с каналом ≥ среднего s50_w48/s54 − 0.0003, а в режиме
LEAD_NOFUT к башням s46/s48 ≥ −0.0002. Ставится после 088f (dir /on: 088f_ < 088g_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
nm, run = "088g_nn_cv_lead_drop3_s63", "nn_cv_lead_drop3_s63"
flags = (r"--epochs 12 --seed 63 --lead-drop 0.3 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
         r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd")
needs = [r"D:\avitoTech\feats\covis_nn\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"]
lines = ["@echo off", "REM 17.11 near transformer + tower + lead + lead-drop 0.3, 12 ep (~5 h): recover honest quality without future"]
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
