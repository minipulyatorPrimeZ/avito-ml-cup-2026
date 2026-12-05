"""17.11: DropoutNet для холодных товаров (--cf-drop 0.3): дальние pair + башня, 3 эп., сиды 21 и 22; база far_imlp s21/s22/s23 (есть val_pred, val2_pred, val2_pred_v3).
Судьи: val3 K-far (j_far.py) — общий и по холодным кандидатам; val2 q>0.9 по холодному/знакомому позитиву; дальний val. Ставятся до сетей на 512 файлах
(dir /on: 088g_ (hold) < 088h_ < 088i_ < 089_), чтобы результат успел войти в их рецепт. CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        r"--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp --cf-drop 0.3")
for nm, run, seed in (("088h_far_imlp_cfd", "far_imlp_cfd", 21), ("088i_far_imlp_cfd_s22", "far_imlp_cfd_s22", 22)):
    lines = ["@echo off", f"REM 17.11 far pair + tower + cf-drop 0.3 (DropoutNet for cold items), seed {seed}, 3 ep; base far_imlp s21/s22/s23",
             rf"if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> runs_{run}.log & goto :eof)",
             f"if not exist runs\\{run}\\submission.parquet (",
             f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {BASE} --seed {seed} >> runs_{run}.log 2>&1",
             ")",
             f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred.parquet %PY% eval_val2.py runs\\{run} >> runs_{run}.log 2>&1",
             f"if exist runs\\{run}\\submission.parquet if not exist runs\\{run}\\val2_pred_v3.parquet %PY% eval_val2.py runs\\{run} --v2 D:\\avitoTech\\val3 --tag v3 >> runs_{run}.log 2>&1",
             f"if exist runs\\{run}\\val2_pred_v3.parquet echo done > tasks\\{nm}.done"]
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print("записано", p)
