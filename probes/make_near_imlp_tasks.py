"""15.11: ближние сети с башней содержания (--item-mlp) и fp32-sim — кандидаты на замену членов финального ансамбля eq6_f32.
Сравнение: pair — с nn_pair12_s36/s37 (fp32), трансформер — с nn_cv_e12s3/e12s4 (fp32); главное — ансамбль с заменой, val по дням и под test.
Ставятся сразу после 085 (порядок dir /on: 085_ < 085a_ < 085aa < 085b_). CRLF, ASCII. Пути — только raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
          r"--exclude-dir %FEATS%\train")
tasks = {
    "085a_nn_pair12_imlp_s45": ("nn_pair12_imlp_s45", r"D:\avitoTech\feats\covis_pair\DONE",
                                f"--epochs 8 --seed 45 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4",
                                "near pair 8+4 with item tower, 8 ep (~2 h)"),
    "085aa_nn_cv_imlp_s46": ("nn_cv_imlp_s46", r"D:\avitoTech\feats\covis_nn\DONE",
                             f"--epochs 12 --seed 46 {COMMON}",
                             "near transformer with item tower, 12 ep (~4 h); tower never tested in transformer (CPU test ok 15.11)"),
}
for nm, (run, need, flags, why) in tasks.items():
    lines = [
        "@echo off",
        f"REM 15.11 {why}. Far tests of --item-mlp (pair): 6 ep +0.0009 single, val2 +0.0005; candidate member of the final ensemble",
        f"if not exist {need} (echo features not ready >> runs_{run}.log & goto :eof)",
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
