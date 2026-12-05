"""15.11: дальние сети с --lead (будущие показы товара у других пользователей; решение пользователя — исследовать как отдельного кандидата).
far_lead s21 / s22 (3 эп., база far_imlp s21/s22/s23 — дальний 0.38593 / 0.38671 / 0.38662, val2 q>0.9 0.31405 / 0.31314 / 0.31419).
Главный судья — val2 q>0.9 (будущее до конца 19.09, как у привата до конца 29.09); val — окно «свой день» (в обучении по умолчанию).
Ставятся после 087_nn_pair12_imlp_s47 и до D1 (dir /on: 087_nn < 087_w_ < 087_wb < 087_x_). CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --lead")
NEED = [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead\DONE", r"D:\avitoTech\val2\lead\DONE"]


def task(nm, run, seed):
    lines = ["@echo off", f"REM 15.11 far pair + item tower + lead (future impressions of the item in other users feeds), seed {seed}, 3 ep; "
             "base far_imlp s21/s22/s23; judge val2 q>0.9 (future until end of 19.09 like private until 29.09)"]
    for nd in NEED:
        lines.append(f"if not exist {nd} (echo features not ready >> runs_{run}.log & goto :eof)")
    lines += [
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {BASE} --seed {seed} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred.parquet (",
        f"  %PY% eval_val2.py runs\\{run} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\val2_pred.parquet echo done > tasks\\{nm}.done",
    ]
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print("записано", p)


task("087_w_far_lead", "far_lead", 21)
task("087_wb_far_lead_s22", "far_lead_s22", 22)
