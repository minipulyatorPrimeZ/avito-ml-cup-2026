"""22.11: H20 R-pre — решающая проверка на 6 эпохах (3 эп. дали Kt +0.0005 (3σ), val +0.0005, val2 q>0.9 +0.0002; кривые — ускорение).
Этап 1 переиспользуем (runs\\far_rpre1, runs\\far_rpre1_s22 уже есть), этап 2 — 6 эпох. Против far_imlp_e6 / far_imlp_e6_s22.
Порядок: '095_' (s69) < '095a' < '095b' < '096'."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
FLAGS = ("--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm "
         "--arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp")
for task, run, st1, seed, base in (("095a_far_rpre_e6", "far_rpre_e6", "far_rpre1", 21, "far_imlp_e6"),
                                   ("095b_far_rpre_e6_s22", "far_rpre_e6_s22", "far_rpre1_s22", 22, "far_imlp_e6_s22")):
    log = f"runs_{run}.log"
    L = [
        "@echo off",
        f"REM 22.11 R-pre (H20) 6 ep, seed {seed}: stage 2 = far base 6 ep from stage-1 weights runs\\{st1} (last); compare with {base}; "
        "judge j_far_trim.py (Kt) + val2 q>0.9 + far val",
        rf"if not exist runs\{st1}\last.pt (echo stage 1 not ready >> {log} & goto :eof)",
        rf"if not exist runs\{run}\submission.parquet (",
        rf'  %PY% nn_rank.py train --data "%DATA%" --out runs\{run} --init-from runs\{st1} --init-from-ckpt last {FLAGS} --seed {seed} >> {log} 2>&1',
        ")",
        rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred.parquet %PY% eval_val2.py runs\{run} >> {log} 2>&1",
        rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred_v3.parquet %PY% eval_val2.py runs\{run} --v2 D:\avitoTech\val3 --tag v3 >> {log} 2>&1",
        rf"if exist runs\{run}\val2_pred_v3.parquet echo done > tasks\{task}.done",
        "",
    ]
    body = CRLF.join(L)
    assert body.count("--epochs 6") == 1 and f"--seed {seed}" in body and "--init-from-ckpt last" in body
    assert not [c for c in body if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in body) and "\n" not in body.replace(CRLF, "")
    p = os.path.join(T, task + ".bat")
    assert not os.path.exists(p)
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(body)
