"""25.11 ночь: far_hz_e6 подтвердился (дальний val +0.0065, val2 q>0.9 +0.0029 к far_muon_lr1_e6) — ближние hz-члены с каналом.
099d5c: val2 / val3 для far_muon_fix_e6 (забыты в 099d5b) и для far_hz_e6, если их нет.
099d6 nn_hz_lead_e10_s86: hz d192 + xcols + канал lead_rnd + Muon WSD, 10 эп., без 32 файлов (OOF), без дистилляции.
099d7 nn_hz_lead_e10_s87: второй сид (пара для ансамбля и шума).
099e2 (pair d256 s85) -> .hold: ниже по приоритету."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"


def write(name, lines):
    body = CRLF.join(lines + [""])
    assert all(ord(c) < 128 for c in body)
    p = os.path.join(T, name)
    assert not os.path.exists(p), p
    open(p + ".tmp", "wb").write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(name)


ev = ["@echo off", "REM 25.11 val2/val3 predictions for far_muon_fix_e6 and far_hz_e6"]
for run in ("far_muon_fix_e6", "far_hz_e6"):
    ev += [rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred.parquet %PY% eval_val2.py runs\{run} >> runs_{run}.log 2>&1",
           rf"if exist runs\{run}\submission.parquet if not exist runs\{run}\val2_pred_v3.parquet %PY% eval_val2.py runs\{run} --v2 D:\avitoTech\val3 --tag v3 >> runs_{run}.log 2>&1"]
ev += [r"if exist runs\far_muon_fix_e6\val2_pred_v3.parquet echo done > tasks\099d5c_eval_far.done"]
write("099d5c_eval_far.bat", ev)

NEAR = (r"--epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 "
        r"--istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd "
        r"--arch hz --d 192 --heads 4 --xcols --pair-cv")
for pre, seed in (("099d6", 86), ("099d7", 87)):
    run = f"nn_hz_lead_e10_s{seed}"
    write(f"{pre}_{run}.bat", [
        "@echo off", f"REM 25.11 near hz (hivaze-style, own code) + channel + Muon WSD, 10 ep, seed {seed}",
        rf"if not exist runs\{run}\submission.parquet (",
        f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} --seed {seed} {NEAR} >> runs_{run}.log 2>&1', ")",
        rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done"])

src = os.path.join(T, "099e2_nn_pair12_lead_d256_e12_s85.bat")
if os.path.exists(src):
    os.replace(src, src + ".hold")
    print("hold 099e2")
