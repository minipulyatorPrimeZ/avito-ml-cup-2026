"""02.12 ночь (H26): дома после s93 — логитный учитель teach_hz7L (2 ч; если его уже скачали с аренды — файлы пропускаются)
и ученик на нём s102 (все файлы, 10 эп.) вместо обычной сети 099df (-> .hold): по теории и пробе ученик сильнее обычной сети."""
import os

T = r"D:\avitoTech\competition\tasks"
p = os.path.join(T, "099df_nn_hz_lead_all_e10_s102.bat")
if os.path.exists(p):
    os.replace(p, p + ".hold")
    print("hold 099df")
RUNS = ("runs\\nn_hz_lead_e10_s86,runs\\nn_hz_lead_e10_s87,runs\\nn_hz_lead_all_e10_s88,runs\\nn_hz_lead_e12_s89,"
        "runs\\nn_hz_lead_all_e12_s90,runs\\nn_hz_lead_all_e12_s91,runs\\nn_hz_lead_all_e12_s92")
TD = r"D:\avitoTech\feats\teach_hz7L"
tasks = {
    "099de5_teach_hz7L": ["@echo off", "REM 02.12 logit-pooled teacher of 7 hz nets (27_teacher.py --pool logit), fixed lead window",
                          rf"if not exist {TD}\DONE %PY% 27_teacher.py --runs {RUNS} --out {TD} --pool logit --lead-fixwin >> runs_teach_hz7L.log 2>&1",
                          rf"if exist {TD}\DONE echo done > tasks\099de5_teach_hz7L.done", ""],
}
run = "nn_hz_lead_kd_all_e10_s102"
FL = (r"--seed 102 --epochs 10 --opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 "
      r"--istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch hz --d 192 --heads 4 --xcols --pair-cv "
      rf"--lead-fixwin --distill 1.0 --distill-dir {TD}")
tasks["099dg_" + run] = ["@echo off", "REM 02.12 H26: hz student of the logit-pooled 7-hz teacher, all files, 10 ep",
                         rf"if not exist {TD}\DONE exit /b",
                         rf"if not exist runs\{run}\submission.parquet (",
                         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {FL} >> runs_{run}.log 2>&1', ")",
                         rf"if exist runs\{run}\submission.parquet echo done > tasks\099dg_{run}.done", ""]
for name, L in tasks.items():
    body = "\r\n".join(L)
    assert all(ord(c) < 128 for c in body)
    q = os.path.join(T, name + ".bat")
    assert not os.path.exists(q)
    open(q + ".tmp", "wb").write(body.encode("ascii"))
    os.replace(q + ".tmp", q)
    print(name)
