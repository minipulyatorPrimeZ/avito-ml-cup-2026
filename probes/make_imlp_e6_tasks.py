"""15.11: решающая проверка --item-mlp на 6 эпохах (2 сида) + val2 для них и для базы 6 эп. CRLF, ASCII."""
import os

T = r"D:\avitoTech\competition\tasks"
FAR6 = ("--aux-pos 1.0 --aux-tau 3 --epochs 6 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim --item-mlp")
tasks = {}
for nm, run, seed in (("084_far_imlp_e6", "far_imlp_e6", 21), ("084b_far_imlp_e6_s22", "far_imlp_e6_s22", 22)):
    tasks[nm] = [
        "@echo off",
        "REM 15.11 decisive 6-epoch check of --item-mlp. 3 ep: far val +0.0005 +- 0.0005 (2 seeds), val2 q>0.9 +0.0015 +- 0.0003 (all 6 seed pairs > 0).",
        "REM Base 6 ep: far_f32_e6 0.38798, far_f32_e6_s22 0.38779. Confirmed if mean of 2 seeds >= +0.0010 far val or val2 q>0.9 >= +0.0010.",
        "if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_" + run + ".log & goto :eof)",
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {FAR6} --seed {seed} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet echo done > tasks\\{nm}.done",
    ]
tasks["084c_val2_e6"] = [
    "@echo off",
    "REM 15.11 val2 for 6-epoch base and --item-mlp nets; own log",
    "if not exist runs\\far_imlp_e6_s22\\submission.parquet (echo e6 not ready >> runs_val2_e6.log & goto :eof)",
    "if not exist runs\\far_imlp_e6_s22\\val2_pred.parquet (",
    "  %PY% eval_val2_all.py --only far_f32_e6,far_f32_e6_s22,far_imlp_e6,far_imlp_e6_s22 >> runs_val2_e6.log 2>&1",
    ")",
    "if exist runs\\far_imlp_e6_s22\\val2_pred.parquet echo done > tasks\\084c_val2_e6.done",
]
for nm, lines in tasks.items():
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    with open(p, "wb") as fh:
        fh.write(("\r\n".join(lines) + "\r\n").encode("ascii"))
    print("записано", p)
