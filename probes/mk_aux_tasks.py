T = r'''@echo off
REM {c}
if not exist D:\avitoTech\feats\covis_pair\DONE (echo pair covis not ready >> runs_{n}.log & goto :eof)
if not exist runs\{n}\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\{n} --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 {a} >> runs_{n}.log 2>&1
)
if exist runs\{n}\submission.parquet echo done > tasks\{t}.done
'''
B = "Base far_ptc12 (val 0.38368, val2 0.33834; val2 seed noise of a paired difference +-0.0003). Judge on val2 (paired_v2.py) and far val"
tasks = [
    ("0615a_far_auxc12", "far_auxc12", "--aux-clean", "11.11 aux head not trained on randomized train feeds (weight 1-q): their order carries no ranker signal, so the aux target there is noise. Expect +0.0002..+0.0005. " + B),
    ("0615b_far_tau3", "far_tau3", "--aux-tau 3", "11.11 aux target temperature 3 (default 10): target concentrated on the top ~3 ranker positions. Tests where the ranker information lives. " + B),
    ("0615c_far_tau30", "far_tau30", "--aux-tau 30", "11.11 aux target temperature 30: target covers ranks 0..~90, distilling the ranker's full order (more bits per feed). " + B),
    ("0615d_far_pdo05", "far_pdo05", "--dropout 0.05", "11.11 pair with dropout 0.05 (transformer with hist-norm: +0.0006 +- 0.0003 on val2). " + B),
]
for t, n, a, c in tasks:
    open(rf"D:\avitoTech\competition\tasks\{t}.bat", "w", newline="\r\n", encoding="ascii").write(T.format(c=c, n=n, a=a, t=t))
    print("ok", t)
E = r'''@echo off
REM 11.11 val2 evaluation of far runs 0615a-d
if not exist D:\avitoTech\val2\DONE (echo val2 not ready >> runs_val2_eval_console.log & goto :eof)
%PY% eval_val2_all.py >> runs_val2_eval_console.log 2>&1
if not errorlevel 1 echo done > tasks\0615z_val2_eval.done
'''
open(r"D:\avitoTech\competition\tasks\0615z_val2_eval.bat", "w", newline="\r\n", encoding="ascii").write(E)
print("ok 0615z")
