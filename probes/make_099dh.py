lines = [
    "@echo off",
    "REM 03.12 H27: gen-2 hz student, teacher = logit pool of 7 gen-1 students (teach_kd7L, computed on vast box C, downloaded home); all files, 10 ep, 2 blocks",
    r"if not exist D:\avitoTech\feats\teach_kd7L\DONE exit /b",
    r"if not exist runs\nn_hz_lead_kd2_all_e10_s104\submission.parquet (",
    r'  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hz_lead_kd2_all_e10_s104 --seed 104 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv --lead-fixwin --distill 1.0 --distill-dir D:\avitoTech\feats\teach_kd7L >> runs_nn_hz_lead_kd2_all_e10_s104.log 2>&1',
    ")",
    r"if exist runs\nn_hz_lead_kd2_all_e10_s104\submission.parquet echo done > tasks\099dh_nn_hz_lead_kd2_all_e10_s104.done",
]
data = ("\r\n".join(lines) + "\r\n").encode("ascii")
assert not any(c < 32 and c not in (10, 13) for c in data), "control chars"
open(r"D:\avitoTech\competition\tasks\099dh_nn_hz_lead_kd2_all_e10_s104.bat", "wb").write(data)
print(data.decode())
