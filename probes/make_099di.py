"""04.12 H33: gen-2 OOF student (teacher teach_kd7L), judged by K against gen-1 OOF students s94 / s96. Writes the task .bat (CRLF, ASCII)."""
import os

T = r"D:\avitoTech\competition\tasks"
name = "099di_nn_hz_lead_kd2_e10_s106"
run = "nn_hz_lead_kd2_e10_s106"
flags = (r"--seed 106 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 "
         r"--ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 "
         r"--heads 4 --xcols --pair-cv --exclude-dir %FEATS%\train --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_kd7L")
lines = [
    "@echo off",
    "REM 04.12 H33: gen-2 hz student OOF (teacher = logit pool of 7 gen-1 students teach_kd7L), 10 ep, 2 blocks; judge K vs s94/s96",
    r"if not exist D:\avitoTech\feats\teach_kd7L\DONE exit /b",
    rf"if not exist runs\{run}\submission.parquet (",
    rf'  %PY% nn_rank.py train --data "%DATA%" --out runs\{run} {flags} >> runs_{run}.log 2>&1',
    ")",
    rf"if exist runs\{run}\submission.parquet echo done > tasks\{name}.done",
]
data = ("\r\n".join(lines) + "\r\n").encode("ascii")
p = os.path.join(T, name + ".bat")
with open(p + ".tmp", "wb") as f:
    f.write(data)
os.replace(p + ".tmp", p)
print(open(p, "rb").read().decode("ascii"))
