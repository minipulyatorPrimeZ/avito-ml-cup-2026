"""15.11: задачи по отчёту Fable D (fable\REPORT_D.md).
D1 far_d256_e6 — решающий тест ёмкости (pair, d256, 8 голов, pair-w 2, lr 5e-4, прогрев 2000, 6 эп.); при отсутствии сабмита — повтор с --max-tokens 8000 (OOM).
После обучения — val2 (eval_val2.py). Ставится между 087_nn_pair12_imlp_s47 и 087a_nn_cv_imlp_s48 (dir /on: 087_nn < 087_x_ < 087a).
D2 far_d256r_e6 (dropout 0.2, wd 0.05) — в .bat.hold: только при подписи переобучения в D1 (train-loss ниже базы на ≥ 0.008 на эп. 4–6 и val2 ≤ +0.0005).
CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000")
NEED = r"D:\avitoTech\feats\covis_pair\DONE"


def task(nm, run, flags, why, ext):
    lines = [
        "@echo off",
        f"REM 15.11 {why}",
        f"if not exist {NEED} (echo features not ready >> runs_{run}.log & goto :eof)",
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {flags} >> runs_{run}.log 2>&1",
        ")",
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  echo retry with max-tokens 8000 >> runs_{run}.log",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {flags} --max-tokens 8000 >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred.parquet (",
        f"  %PY% eval_val2.py runs\\{run} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\val2_pred.parquet echo done > tasks\\{nm}.done",
    ]
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
    p = os.path.join(T, nm + ext)
    assert not os.path.exists(p) and not os.path.exists(os.path.join(T, nm + ".bat")), p
    with open(p, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print("записано", p)


task("087_x_far_d256_e6", "far_d256_e6", BASE,
     "Fable D1: decisive capacity test, pair x2 width with lr 1/width, 6 ep; base far_imlp_e6 0.38902 / _s22 0.38851; yes if val2 q>0.9 >= +0.0012 to both and far val >= +0.0015",
     ".bat")
task("087_y_far_d256r_e6", "far_d256r_e6", BASE + " --dropout 0.2 --wd 0.05",
     "Fable D2: only if D1 shows overfitting (train-loss lower by >= 0.008 at ep 4-6 and val2 <= +0.0005)",
     ".bat.hold")
