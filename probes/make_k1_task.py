"""Генерирует задачу очереди K1 (дообучение на val по 5 фолдам пользователей) для одного ученика. CRLF, ASCII.
python make_k1_task.py <task_prefix> <base_run> <seed>"""
import sys

prefix, base, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
lr = sys.argv[4] if len(sys.argv) > 4 else "1e-4"
ep = sys.argv[5] if len(sys.argv) > 5 else "3"
tag = sys.argv[6] if len(sys.argv) > 6 else "k1"
name = f"{prefix}_{tag}_{base.split('_')[-1]}"
arch = (r"--istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 "
        r"--xcols --pair-cv --lead-fixwin")
L = ["@echo off",
     f"REM 05.12 J1: fine-tune on val, 5 user folds, base {base}; lr {lr} AdamW, {ep} ep, no distill, EMA off, predict --ckpt last",
     f"if not exist runs\\{base}\\model.pt exit /b"]
for k in range(5):
    o = f"runs\\{tag}_{base}_f{k}"
    L += [f"if not exist {o}\\pred_last.ok (",
          f"  %PY% nn_rank.py train --data \"%DATA%\" --out {o} --seed {seed * 10 + k} --epochs {ep} --opt adamw --sched wsd --cooldown 0.2 "
          f"--lr {lr} --wd 0.02 --warmup 20 --aux-pos 1.0 --aux-tau 3 --eval-every 1000000 --ema 0 {arch} "
          f"--init-from runs\\{base} --ft-val-fold {k} --ft-val-nfold 5 >> runs_{tag}_{base}.log 2>&1",
          f"  if exist {o}\\last.pt %PY% nn_rank.py predict --data \"%DATA%\" --out {o} --ckpt last {arch} --ft-val-fold {k} --ft-val-nfold 5 >> runs_{tag}_{base}.log 2>&1",
          f"  if exist {o}\\submission.parquet echo ok > {o}\\pred_last.ok",
          ")"]
L.append(" && ".join([]) or "set K1OK=1")
for k in range(5):
    L.append(f"if not exist runs\\{tag}_{base}_f{k}\\pred_last.ok set K1OK=0")
L.append(f"if \"%K1OK%\"==\"1\" echo done > tasks\\{name}.done")
p = rf"D:\avitoTech\competition\tasks\{name}.bat"
open(p, "wb").write(("\r\n".join(L) + "\r\n").encode("ascii"))
print(p)
