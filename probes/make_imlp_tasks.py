"""15.11: val2 для far_imlp_s22 после учителя (свой лог: eval_val2_all сам дописывает runs_val2_eval.log — двойная запись заблокирована),
третий сид --item-mlp (s23) + его val2. CRLF, ASCII."""
import os

T = r"D:\avitoTech\competition\tasks"
FAR = ("--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
       "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp")
tasks = {
    "081a_val2_imlp22": [
        "@echo off",
        "REM 15.11 val2 for far_imlp_s22 (0809 failed: its stdout and the script both appended runs_val2_eval.log)",
        "if not exist runs\\far_imlp_s22\\val2_pred.parquet (",
        "  %PY% eval_val2_all.py --only far_imlp_s22 >> runs_val2_imlp.log 2>&1",
        ")",
        "if exist runs\\far_imlp_s22\\val2_pred.parquet echo done > tasks\\081a_val2_imlp22.done",
    ],
    "083_far_imlp_s23": [
        "@echo off",
        "REM 15.11 third seed of --item-mlp: s21 -0.0006, s22 +0.0016 paired on far val (mean +0.0005 +- 0.0005, grey zone); val2 q>0.9 s21 +0.0019",
        "if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_far_imlp_s23.log & goto :eof)",
        "if not exist runs\\far_imlp_s23\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\far_imlp_s23 {FAR} --seed 23 >> runs_far_imlp_s23.log 2>&1",
        ")",
        "if exist runs\\far_imlp_s23\\submission.parquet if not exist runs\\far_imlp_s23\\val2_pred.parquet (",
        "  %PY% eval_val2_all.py --only far_imlp_s23 >> runs_val2_imlp.log 2>&1",
        ")",
        "if exist runs\\far_imlp_s23\\val2_pred.parquet echo done > tasks\\083_far_imlp_s23.done",
    ],
}
for nm, lines in tasks.items():
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(("\r\n".join(lines) + "\r\n").encode("ascii"))
    print("записано", p)
os.replace(os.path.join(T, "0809_val2_imlp.bat"), os.path.join(T, "0809_val2_imlp.bat.hold"))
print("0809 -> .hold")
