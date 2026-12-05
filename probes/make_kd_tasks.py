"""Задачи очереди 15.11: val2 для --item-mlp, учитель (27_teacher.py), ученики --distill (2 сида). CRLF, ASCII."""
import os

T = r"D:\avitoTech\competition\tasks"
FAR = ("--aux-pos 1.0 --aux-tau 3 --epochs 3 --eval-every 6000 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 "
       "--hist-norm --arch pair --pair-cv --pair-topk 8 --pair-last 4 --fp32-sim")
TD = r"D:\avitoTech\feats\teach_far"
tasks = {
    "0809_val2_imlp": [
        "@echo off",
        "REM 15.11 val2 (random train feeds days 11-13) for far_imlp, far_imlp_s22: compare with far_f32 seeds on q > 0.9",
        "if not exist runs\\far_imlp_s22\\submission.parquet (echo far_imlp_s22 not ready >> runs_val2_eval.log & goto :eof)",
        "if not exist runs\\far_imlp_s22\\val2_pred.parquet (",
        "  %PY% eval_val2_all.py --only far_imlp,far_imlp_s22 >> runs_val2_eval.log 2>&1",
        ")",
        "if exist runs\\far_imlp_s22\\val2_pred.parquet echo done > tasks\\0809_val2_imlp.done",
    ],
    "081_teach_far": [
        "@echo off",
        "REM 15.11 distillation teacher: z-sum of far_f32 s21/s22/s23 (rel, in-sample) for every train candidate of days 0-8 -> feats\\teach_far",
        f"if not exist {TD}\\DONE (",
        f"  %PY% 27_teacher.py --runs runs\\far_f32,runs\\far_f32_s22,runs\\far_f32_s23 --out {TD} --day-max 8 >> runs_teach_far.log 2>&1",
        ")",
        f"if exist {TD}\\DONE echo done > tasks\\081_teach_far.done",
    ],
}
for nm, seed in (("082_far_kd", 21), ("082b_far_kd_s22", 22)):
    run = nm.replace("082_", "").replace("082b_", "")
    tasks[nm] = [
        "@echo off",
        "REM 15.11 distillation student (--distill 1.0, soft target = 3-seed far ensemble, plus hard labels). Hypothesis: dense soft target over all",
        "REM candidates adds training signal (Fable A: bottleneck = signal volume). Base: far_f32 seeds mean 0.38579, teacher ensemble 0.38659.",
        "REM Copying the teacher gives ~+0.0005..0.0008; dense-signal effect >= +0.0015 on mean of 2 seeds. Refuted if mean <= +0.0005.",
        f"if not exist {TD}\\DONE (echo teacher not ready >> runs_{run}.log & goto :eof)",
        f"if not exist runs\\{run}\\submission.parquet (",
        f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{run} {FAR} --seed {seed} --distill 1.0 --distill-dir {TD} >> runs_{run}.log 2>&1",
        ")",
        f"if exist runs\\{run}\\submission.parquet echo done > tasks\\{nm}.done",
    ]
for nm, lines in tasks.items():
    p = os.path.join(T, nm + ".bat")
    assert not os.path.exists(p), p
    s = "\r\n".join(lines) + "\r\n"
    s.encode("ascii")
    with open(p, "wb") as fh:
        fh.write(s.encode("ascii"))
    print("записано", p)
