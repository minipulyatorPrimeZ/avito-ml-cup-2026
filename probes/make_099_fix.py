"""25.11: правка очереди: pair Muon+KD (099c, 099e) — .hold; вместо них pair + канал + Muon без KD (099c2, s84) и pair d256 AdamW второй сид (099e2, s85)."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
for f in ("099c_nn_pair12_lead_mkd_e16_s81.bat", "099e_nn_pair12_lead_mkd_d192_s83.bat"):
    os.replace(os.path.join(T, f), os.path.join(T, f + ".hold"))
COMMON = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train "
          r"--lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4")
for pre, run, extra, note in (
        ("099c2", "nn_pair12_lead_muon_e12_s84", "--epochs 12 --seed 84 --opt muon --sched wsd --lr 1e-3 --wd 0.02", "pair + channel + Muon, no KD; vs s55, s57, s79"),
        ("099e2", "nn_pair12_lead_d256_e12_s85", "--epochs 12 --seed 85 --d 256 --heads 8 --pair-w 2 --lr 5e-4 --warmup 2000", "pair d256 AdamW, 2nd seed of s75")):
    L = ["@echo off", f"REM 25.11 {note}", rf"if not exist runs\{run}\submission.parquet (",
         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {extra} {COMMON} >> runs_{run}.log 2>&1', ")",
         rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done", ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body)
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p)
    open(p + ".tmp", "wb").write(body.encode("ascii")); os.replace(p + ".tmp", p)
    print(os.path.basename(p))
