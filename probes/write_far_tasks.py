import os
T = r"D:\avitoTech\competition\tasks"
# 1) old near-val long runs: put on hold (runner only picks *.bat)
for f in ["030_nn_aux_e12", "035_stack_e12_bg", "040_nn_hl2_e8", "050_nn_l3_e8"]:
    p = os.path.join(T, f + ".bat")
    if os.path.exists(p):
        os.replace(p, p + ".hold")
FAR = "--day-max 8 --ist-eval-window 2"
runs = [
    ("021_far_e3", "far_e3", f"--epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat {FAR}",
     "far base: istat + EMA, 3 epochs, train only 06-14.09, val 8-10 days later (like private)"),
    ("022_far_e3_s2", "far_e3_s2", f"--epochs 3 --eval-every 6000 --seed 22 --ema 0.999 --istat {FAR}",
     "same as far_e3 with another seed: noise level of far comparisons"),
    ("023_far_e3_noist", "far_e3_noist", f"--epochs 3 --eval-every 6000 --seed 21 --ema 0.999 {FAR}",
     "far without item/user stats from train: do train statistics survive 8-10 days?"),
    ("024_far_e3_noema", "far_e3_noema", f"--epochs 3 --eval-every 6000 --seed 21 --istat {FAR}",
     "far without EMA: does EMA help at distance (near: +0.0017 val, -0.0004 public)?"),
    ("025_far_e6", "far_e6", f"--epochs 6 --eval-every 10000 --seed 21 --ema 0.999 --istat {FAR}",
     "far, 6 epochs: does longer training still help at distance?"),
]
for task, out, flags, comment in runs:
    lines = [
        "@echo off",
        f"REM 08.11 far validation: {comment}",
        f"if not exist runs\{out}\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\{out} --aux-pos 0.3 {flags} >> runs_{out}.log 2>&1",
        ")",
        f"if exist runs\{out}\submission.parquet echo done > tasks\{task}.done",
    ]
    p = os.path.join(T, task + ".bat")
    open(p + ".tmp", "w", encoding="ascii", newline="\r\n").write("\n".join(lines) + "\n")
    os.replace(p + ".tmp", p)
print(sorted(os.listdir(T)))
print(open(os.path.join(T, "021_far_e3.bat"), encoding="ascii").read())
