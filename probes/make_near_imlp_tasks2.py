"""15.11 13:00: вторая пара ближних сетей с башней содержания (--item-mlp, fp32-sim) — чтобы башенная часть финального ансамбля не держалась на одном сиде.
Итог первой пары: nn_pair12_imlp_s45 0.39286, nn_cv_imlp_s46 0.39209; состав T2 (башни ×2) + 2·стек5 val 0.39477 (к eq6 + 2·стек5 +0.0011 ± 0.0004, под test +0.0008).
Ставятся после 086c (порядок dir /on: 086c_ < 087_ < 087a_). CRLF, ASCII. Пути — только raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
          r"--exclude-dir %FEATS%\train")
tasks = {
    "087_nn_pair12_imlp_s47": ("nn_pair12_imlp_s47", r"D:\avitoTech\feats\covis_pair\DONE",
                               f"--epochs 8 --seed 47 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4",
                               "near pair 8+4 with item tower, 8 ep (~2.5 h), second seed"),
    "087a_nn_cv_imlp_s48": ("nn_cv_imlp_s48", r"D:\avitoTech\feats\covis_nn\DONE",
                            f"--epochs 12 --seed 48 {COMMON}",
                            "near transformer with item tower, 12 ep (~4 h), second seed"),
}
for nm, (run, need, flags, why) in tasks.items():
    lines = [
        "@echo off",
        f"REM 15.11 {why}. First seeds: pair s45 0.39286, transformer s46 0.39209; ensemble with towers x2 + 2 stack5 val 0.39477",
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
