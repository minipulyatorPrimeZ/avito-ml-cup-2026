"""22.11: R-pre (H20) — предобучение на одной голове ранкера (1/3 эпохи: --main-w 0 --epochs 1 --train-every 3), затем обычная дальняя база
3 эп. с этих весов (--init-from ... --init-from-ckpt last). Два сида (s21, s22) против far_imlp / far_imlp_s22. Условия запуска выполнены 22.11:
far_imlp - far_nohead = +0.0065 val / Kt +0.0042 (12σ); far_shufhead - far_nohead = +0.0005 val / Kt -0.0004 (< 70% выигрыша головы).
Порядок: '092azac' (идёт) < '092azad' < '092azae' < '092b'. Шаблон — 092azabf_far_shufhead.bat."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092azabf_far_shufhead.bat"), "rb").read().decode("ascii")
lines = src.split(CRLF)
assert lines[0] == "@echo off" and lines[1].startswith("REM ") and lines[3].startswith(r"if not exist runs\far_shufhead\submission.parquet (")
train = lines[4]
assert train.count("--aux-shuffle --seed 21") == 1 and train.count(r"runs\far_shufhead") == 1 and train.endswith(">> runs_far_shufhead.log 2>&1")
CHK = lines[2]
assert CHK.startswith(r"if not exist D:\avitoTech\feats\covis_pair\DONE")

for task, seed in (("092azad_far_rpre", 21), ("092azae_far_rpre_s22", 22)):
    sfx = "" if seed == 21 else "_s22"
    r1, r2, lg = "far_rpre1" + sfx, "far_rpre" + sfx, "runs_far_rpre" + sfx + ".log"
    t1 = train.replace(r"runs\far_shufhead", "runs\\" + r1).replace("--aux-shuffle --seed 21", f"--seed {seed}")
    t1 = t1.replace("--epochs 3 --eval-every 6000", "--main-w 0 --epochs 1 --train-every 3 --eval-every 100000").replace("runs_far_shufhead.log", lg)
    t2 = train.replace(r"runs\far_shufhead", "runs\\" + r2 + " --init-from runs\\" + r1 + " --init-from-ckpt last")
    t2 = t2.replace("--aux-shuffle --seed 21", f"--seed {seed}").replace("runs_far_shufhead.log", lg)
    for t in (t1, t2):
        assert "shuf" not in t and f"--seed {seed}" in t and "--aux-pos 1.0 --aux-tau 3" in t and "--item-mlp" in t
    out = [
        "@echo off",
        f"REM 22.11 R-pre (H20) seed {seed}: stage 1 = 1/3 epoch ranker head only (--main-w 0), stage 2 = far base 3 ep from stage-1 weights; "
        f"compare with far_imlp{sfx}; judge j_far_trim.py (Kt) + val2 q>0.9 + far val + cat_decomp.py",
        CHK.replace("runs_far_shufhead.log", lg),
        "if not exist runs\\" + r1 + "\\submission.parquet (",
        t1,
        ")",
        "if not exist runs\\" + r1 + "\\submission.parquet goto :eof",
        "if not exist runs\\" + r2 + "\\submission.parquet (",
        t2,
        ")",
        "if exist runs\\" + r2 + "\\submission.parquet if not exist runs\\" + r2 + "\\val2_pred.parquet %PY% eval_val2.py runs\\" + r2 + " >> " + lg + " 2>&1",
        "if exist runs\\" + r2 + "\\submission.parquet if not exist runs\\" + r2 + "\\val2_pred_v3.parquet %PY% eval_val2.py runs\\" + r2
        + r" --v2 D:\avitoTech\val3 --tag v3 >> " + lg + " 2>&1",
        "if exist runs\\" + r2 + "\\val2_pred_v3.parquet echo done > tasks\\" + task + ".done",
        "",
    ]
    s = CRLF.join(out)
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
    assert (chr(92) + "r" + chr(92) + "n") not in s
    p = os.path.join(T, task + ".bat")
    with open(p + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(s)
