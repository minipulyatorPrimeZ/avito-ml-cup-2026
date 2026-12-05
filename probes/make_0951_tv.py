"""22.11 спринт «топ-1 паблика»: 8 членов eq_L8b дообучаются 1/4 эпохи train (каждый 4-й файл) с лентами val x10 (--train-val 10) — *_tv,
и контроль — то же без val — *_ft0. lr 2e-4, warmup 300, EMA 0.999, предсказание --ckpt last (оценка на val у *_tv нечестна).
Паблик: eq_L8b_tv против eq_L8b_ft0 (вклад val) и eq_L8b_ft0 против eq_L8b (вклад дообучения).
Порядок: '095_' (s69) < '0951a'..'0951h' (tv) < '0952a'..'0952h' (ft0) < '095a' (R-pre e6)."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
PAIR = "--arch pair --pair-cv --pair-topk 8 --pair-last 4"
COMMON = r"--aux-pos 1.0 --aux-tau 3 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd"
MEMBERS = [("nn_pair12_lead_e12_s55", 55, PAIR), ("nn_pair12_lead_e12_s57", 57, PAIR), ("nn_pair12_lead_e12_all_s61", 61, PAIR),
           ("nn_pair12_lead_e16_s64", 64, PAIR), ("nn_cv_lead_s50", 50, ""), ("nn_cv_lead_s54", 54, ""),
           ("nn_cv_lead_do05_s56", 56, "--dropout 0.05"), ("nn_cv_lead_all_s62", 62, "")]
for mode, prefix, extra in (("tv", "0951", "--train-val 10 "), ("ft0", "0952", "")):
    for letter, (m, seed, arch) in zip("abcdefgh", MEMBERS):
        assert os.path.exists(os.path.join(r"D:\avitoTech\competition\runs", m, "model.pt")), m
        run = f"{m}_{mode}"
        task = f"{prefix}{letter}_{mode}_s{seed}"
        log = f"runs_{run}.log"
        cmd = (rf'  %PY% nn_rank.py train --data "%DATA%" --out runs\{run} --init-from runs\{m} --init-from-ckpt best '
               rf"--epochs 1 --train-every 4 --lr 2e-4 --warmup 300 --eval-every 100000 --ckpt last {extra}--seed {seed + 1000} "
               rf"{COMMON} {arch}".rstrip() + rf" >> {log} 2>&1")
        L = ["@echo off",
             f"REM 22.11 public sprint: fine-tune {m} 1/4 epoch ({'with val feeds x10' if mode == 'tv' else 'control, no val'}), predict last",
             rf"if not exist runs\{m}\model.pt (echo base not ready >> {log} & goto :eof)",
             rf"if not exist runs\{run}\submission.parquet (",
             cmd,
             ")",
             rf"if exist runs\{run}\submission.parquet echo done > tasks\{task}.done",
             ""]
        body = CRLF.join(L)
        assert not [c for c in body if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in body) and "\n" not in body.replace(CRLF, "")
        assert ("--train-val 10" in body) == (mode == "tv")
        p = os.path.join(T, task + ".bat")
        assert not os.path.exists(p)
        with open(p + ".tmp", "wb") as fh:
            fh.write(body.encode("ascii"))
        os.replace(p + ".tmp", p)
        print(task, "|", cmd[:60], "...", cmd[-120:])
