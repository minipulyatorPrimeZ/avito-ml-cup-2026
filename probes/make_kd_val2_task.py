"""15.11: val2 для учеников дистилляции (far_kd, far_kd_s22) — после 082b, до 083. CRLF, ASCII."""
import os

p = r"D:\avitoTech\competition\tasks\082c_val2_kd.bat"
lines = [
    "@echo off",
    "REM 15.11 val2 (q>0.9) for distillation students far_kd, far_kd_s22; own log (eval_val2_all itself appends runs_val2_eval.log)",
    "if not exist runs\\far_kd_s22\\submission.parquet (echo students not ready >> runs_val2_kd.log & goto :eof)",
    "if not exist runs\\far_kd_s22\\val2_pred.parquet (",
    "  %PY% eval_val2_all.py --only far_kd,far_kd_s22 >> runs_val2_kd.log 2>&1",
    ")",
    "if exist runs\\far_kd_s22\\val2_pred.parquet echo done > tasks\\082c_val2_kd.done",
]
assert not os.path.exists(p)
with open(p, "wb") as fh:
    fh.write(("\r\n".join(lines) + "\r\n").encode("ascii"))
print("записано", p)
