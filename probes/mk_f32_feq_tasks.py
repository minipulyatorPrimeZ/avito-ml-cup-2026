import os

D = r"D:\avitoTech\competition\tasks"
BASE = ("--aux-pos 1.0 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
        "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --aux-tau 3")
tasks = [
    ("071c_far_f32", "far_f32", "--fp32-sim",
     "14.11 Fable audit finding 1: einsum under autocast computes the cos matrix in bf16 (step 0.0039), also the top-8 selection key in pair. "
     "Train and evaluate with fp32 cos. Base far_tau3w1 0.38585 (and its fp32 re-prediction). Prediction: +0.0003 inference + 0..+0.001 training"),
    ("071d_far_feq", "far_feq", "--feed-eq 130",
     "14.11 Fable audit suspicion 5: batches are capped by max_tokens and the loss is a mean over feeds, so a feed's gradient weight is ~ its length "
     "(feeds <= 50 candidates: 52% of feeds, 26% of weight). Equal feed weight. Base far_tau3w1 0.38585. Sign unknown, +-0.001..0.003; look by feed-length buckets"),
]
for t, n, extra, c in tasks:
    T = ("@echo off\r\n"
         f"REM {c}\r\n"
         f"if not exist D:\\avitoTech\\feats\\covis_pair\\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)\r\n"
         f"if not exist runs\\{n}\\submission.parquet (\r\n"
         f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} {BASE} {extra} >> runs_{n}.log 2>&1\r\n"
         ")\r\n"
         f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
    open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
    print(T)
