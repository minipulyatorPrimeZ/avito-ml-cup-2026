"""17.11: сети на всех 512 файлах train (без --exclude-dir) по текущему рецепту: pair 12 эп. и трансформер 12 эп., обе с башней и каналом будущего (lead_rnd).
+6% данных (≈ +0.0003); судьи K/R для них нет (OOF нет) — берём по аналогии с сетями на 480 файлах. Ставятся после 088fz (dir /on: 088fz < 088g_ (hold) < 089_ < 089a_).
CRLF, ASCII, пути — raw-строки."""
import os

T = r"D:\avitoTech\competition\tasks"
COMMON = r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd"
tasks = {
    "089_nn_pair12_lead_e12_all_s61": ("nn_pair12_lead_e12_all_s61", [r"D:\avitoTech\feats\covis_pair\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"],
                                       f"--epochs 12 --seed 61 {COMMON} --arch pair --pair-cv --pair-topk 8 --pair-last 4",
                                       "pair + tower + lead, 12 ep, all 512 files (~3.3 h)"),
    "089a_nn_cv_lead_all_s62": ("nn_cv_lead_all_s62", [r"D:\avitoTech\feats\covis_nn\DONE", r"D:\avitoTech\feats\lead_rnd\DONE"],
                                f"--epochs 12 --seed 62 {COMMON}",
                                "transformer + tower + lead, 12 ep, all 512 files (~5 h)"),
}
for nm, (run, needs, flags, why) in tasks.items():
    lines = ["@echo off", f"REM 17.11 {why}"]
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
