"""16.11 (по отчёту Fable E): far_leadr_e6 — канал будущего (поток случайных лент) на 6 эпохах: держится ли выигрыш при дообученной сети.
База: far_imlp_e6 0.38902, far_imlp_e6_s22 0.38851. Оценки val2 (поток случайных лент): полное будущее (rnd), предел «свой день» (rnd_c0, аналог 29.09),
«свой день + 1» (rnd_c1, аналог 28.09). Судья J = 0.38·Δ(c0, все) + 0.38·Δ(c1, дни 11–12) + 0.24·Δ(rnd, день 11); критерий J ≥ +0.0015 — канал аддитивен.
Ставится после 088a (dir /on: 088a_ < 088aa < 088b). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
nm, run = "088aa_far_leadr_e6", "far_leadr_e6"
flags = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm "
         r"--arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead --lead-dir D:\avitoTech\feats\lead_rnd --seed 21")
needs = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE", r"D:\avitoTech\val2\lead_rnd\DONE"]
lines = ["@echo off", "REM 16.11 Fable E: far pair + tower + lead (random-feed stream), 6 ep; base far_imlp_e6 / _s22; judge J on val2 with lead caps"]
for nd in needs:
    lines.append(f"if not exist {nd} (echo features not ready >> runs_{run}.log & goto :eof)")
lines += [
    f"if not exist runs\\{run}\\submission.parquet (",
    f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {flags} >> runs_{run}.log 2>&1",
    ")",
    f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred_rnd.parquet %PY% eval_val2.py runs\\{run} --lead-sub lead_rnd --tag rnd >> runs_{run}.log 2>&1",
    f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred_rnd_c0.parquet %PY% eval_val2.py runs\\{run} --lead-sub lead_rnd --lead-cap 0 --tag rnd_c0 >> runs_{run}.log 2>&1",
    f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred_rnd_c1.parquet %PY% eval_val2.py runs\\{run} --lead-sub lead_rnd --lead-cap 1 --tag rnd_c1 >> runs_{run}.log 2>&1",
    f"if exist runs\\{run}\\val2_pred_rnd_c1.parquet echo done > tasks\\{nm}.done",
]
txt = "\r\n".join(lines) + "\r\n"
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
p = os.path.join(T, nm + ".bat")
assert not os.path.exists(p), p
with open(p, "wb") as fh:
    fh.write(txt.encode("ascii"))
print("записано", p)
