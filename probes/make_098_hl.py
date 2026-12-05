"""22.11: задачи HL-1..HL-3 исследователя «реконструкция лидера» (agents/REPORT_2211_leader.md) — как .bat.hold (в очередь не попадают до переименования).
098a — pair d256 12 эп. (s75), 098b — pair 24 эп. (s73), 098c — трансформер ReLU 16 эп. (s74). Ближние: --exclude-dir (OOF на 32 файлах для судей K / R)."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim "
        r"--exclude-dir %FEATS%\train --lead --lead-dir D:\avitoTech\feats\lead_rnd")
PAIR = "--arch pair --pair-cv --pair-topk 8 --pair-last 4"
TASKS = [
    ("098a", "nn_pair12_lead_d256_e12_s75", 12, 75, PAIR + " --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000",
     "HL-1 near pair d256 12 ep (~5 h): width on near nets; vs s55, s57 (e12) and s64, s69 (e16)"),
    ("098b", "nn_pair12_lead_e24_s73", 24, 73, PAIR, "HL-2 near pair 24 ep (~6.4 h): epochs past 16; vs s64, s69"),
    ("098c", "nn_cv_lead_e16_s74", 16, 74, "", "HL-3 near transformer ReLU 16 ep (~6 h): new recipe past 12 ep; vs s50, s54, s56"),
]
for pre, run, ep, seed, extra, note in TASKS:
    log = f"runs_{run}.log"
    cmd = f"%PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} --epochs {ep} --seed {seed} {BASE} {extra}".rstrip()
    L = ["@echo off",
         f"REM 22.11 {note}",
         rf"if not exist D:\avitoTech\feats\covis_pair\DONE (echo features not ready >> {log} & goto :eof)",
         rf"if not exist D:\avitoTech\feats\lead_rnd\DONE (echo features not ready >> {log} & goto :eof)",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  {cmd} >> {log} 2>&1",
         ")",
         rf"if not exist runs\{run}\submission.parquet (",
         f"  echo retry with max-tokens 8000 >> {log}",
         f"  {cmd} --max-tokens 8000 >> {log} 2>&1",
         ")",
         rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done",
         ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body) and not [c for c in body if ord(c) < 32 and c not in "\r\n"]
    assert "\n" not in body.replace(CRLF, "")
    p = os.path.join(T, f"{pre}_{run}.bat.hold")
    assert not os.path.exists(p) and not os.path.exists(p[:-5])
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(os.path.basename(p), "|", cmd[-170:])
