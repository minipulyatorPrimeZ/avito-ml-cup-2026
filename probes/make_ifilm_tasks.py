"""15.11: что именно даёт --item-mlp — категория или ёмкость. 3 эп., 2 сида каждого + val2. Сравнение — с far_imlp s21/s22/s23. CRLF, ASCII."""
import os

T = r"D:\avitoTech\competition\tasks"
FAR = ("--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
       "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp")
VAR = {
    "085": ("far_ifilm", "--item-film",
            "category-conditioned item tower (FiLM bias on hidden layer by category; starts equal to --item-mlp). Hypothesis: content is read differently per category"),
    "086": ("far_imlp_h4", "--item-mlp-h 4",
            "wider item tower (hidden 4d instead of 2d). Separates capacity from nonlinearity"),
}
tasks = {}
for code, (run, flag, why) in VAR.items():
    for suf, seed in (("", 21), ("b", 22)):
        r = run if seed == 21 else f"{run}_s22"
        nm = f"{code}{suf}_{r}"
        tasks[nm] = [
            "@echo off",
            f"REM 15.11 {why}. 3 ep; compare with far_imlp s21/s22/s23 (far val and val2 q>0.9), base far_f32 seeds",
            f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{r}.log & goto :eof)",
            f"if not exist runs\\{r}\\submission.parquet (",
            f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{r} {FAR} {flag} --seed {seed} >> runs_{r}.log 2>&1",
            ")",
            f"if exist runs\\{r}\\submission.parquet echo done > tasks\\{nm}.done",
        ]
    tasks[f"{code}c_val2_{run}"] = [
        "@echo off",
        f"REM 15.11 val2 for {run}, {run}_s22; own log",
        f"if not exist runs\\{run}_s22\\submission.parquet (echo not ready >> runs_val2_{run}.log & goto :eof)",
        f"if not exist runs\\{run}_s22\\val2_pred.parquet (",
        f"  %PY% eval_val2_all.py --only {run},{run}_s22 >> runs_val2_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}_s22\\val2_pred.parquet echo done > tasks\\{code}c_val2_{run}.done",
    ]
for nm, lines in tasks.items():
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(("\r\n".join(lines) + "\r\n").encode("ascii"))
    print("записано", p)
