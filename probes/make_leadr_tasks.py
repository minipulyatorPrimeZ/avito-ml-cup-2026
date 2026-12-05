"""16.11 ночь: far_leadr — то же, что far_lead, но признаки будущего для обучения на потоке как у test (только случайные ленты train, feats\\lead_rnd).
Причина: far_lead на val2 с потоком train +0.0025, с потоком случайных лент (как test) +0.0012 — половина эффекта теряется на несовпадении потока.
Судья — val2 с потоком случайных лент (val2\\lead_rnd); база — far_imlp s21/s22/s23 и far_lead s21/s22 (val2_pred_rnd).
Ставятся после 087a_nn_cv_imlp_s48 (dir /on: 087a_ < 087b_ < 087c_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead --lead-dir D:\avitoTech\feats\lead_rnd")
NEED = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE", r"D:\avitoTech\val2\lead_rnd\DONE"]


def task(nm, run, seed):
    lines = ["@echo off", f"REM 16.11 far pair + tower + lead trained on random-feed stream (like test), seed {seed}, 3 ep; judge val2 with random-feed stream"]
    for nd in NEED:
        lines.append(f"if not exist {nd} (echo features not ready >> runs_{run}.log & goto :eof)")
    lines += [
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {BASE} --seed {seed} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred_rnd.parquet (",
        f"  %PY% eval_val2.py runs\\{run} --lead-sub lead_rnd --tag rnd >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\val2_pred_rnd.parquet echo done > tasks\\{nm}.done",
    ]
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print("записано", p)


task("087b_far_leadr", "far_leadr", 21)
task("087c_far_leadr_s22", "far_leadr_s22", 22)
