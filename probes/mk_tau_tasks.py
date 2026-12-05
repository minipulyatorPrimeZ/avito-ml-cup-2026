P = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos {w} --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm {arch} --aux-tau {tau} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
PAIR = "--arch pair --pair-cv --pair-topk 8 --pair-last 4"
tasks = [
    ("0616a_far_tau1", "far_tau1", PAIR, 1, 0.3, "12.11 aux tau 1 (pair 8+4). Monotone so far: tau 30 -0.0023 / tau 10 0 / tau 3 +0.0011 (val2), far val -0.0039 / 0 / +0.0011. Ranker info sits at the very top of its order. Does it keep improving? Base far_ptc12, compare also with far_tau3"),
    ("0616b_far_htau3", "far_htau3", "", 3, 0.3, "12.11 transformer with aux tau 3: does the sharper ranker target help the other family too? Base far_hn_e3 (val 0.38153)"),
    ("0616c_far_tau3w1", "far_tau3w1", PAIR, 3, 1.0, "12.11 pair, aux tau 3 with aux weight 1.0 (default 0.3): a sharper target has lower entropy, so the effective weight of the aux gradient changed; test whether more weight on the top-of-ranker signal helps. Base far_tau3"),
]
for t, n, arch, tau, w, c in tasks:
    open(rf"D:\avitoTech\competition\tasks\{t}.bat", "w", newline="\r\n", encoding="ascii").write(P.format(c=c, n=n, arch=arch, tau=tau, w=w, t=t))
    print("ok", t)
E = r'''@echo off
REM 12.11 val2 evaluation of far runs 0616a-c
if not exist D:\avitoTech\val2\DONE (echo val2 not ready >> runs_val2_eval_console.log & goto :eof)
%PY% eval_val2_all.py >> runs_val2_eval_console.log 2>&1
if not errorlevel 1 echo done > tasks\0616z_val2_eval.done
'''
open(r"D:\avitoTech\competition\tasks\0616z_val2_eval.bat", "w", newline="\r\n", encoding="ascii").write(E)
src = open(r"D:\avitoTech\competition\tasks\062_nn_cv_e12s2_resume2.bat", encoding="ascii").read()
src = src.replace("062_nn_cv_e12s2_resume2", "0629_nn_cv_e12s2_resume3").replace("REM 11.11 second resume", "REM 12.11 third resume (paused for the aux-tau tests); 11.11 second resume")
open(r"D:\avitoTech\competition\tasks\0629_nn_cv_e12s2_resume3.bat", "w", newline="\r\n", encoding="ascii").write(src.replace("\r\n", "\n"))
print("ok 0629")
