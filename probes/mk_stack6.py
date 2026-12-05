import os

d = r"D:\avitoTech\competition"
src = open(os.path.join(d, "run_stack5_cpu.bat"), "rb").read().decode("ascii")
nl = "\r\n"
new_feats = [("nn_cv_e12s3", "nn_e12s3"), ("nn_cv_e12s4", "nn_e12s4"), ("nn_pair12_s36", "nn_s36"), ("nn_pair12_s37", "nn_s37"),
             ("nn_pair24_s38", "nn_s38"), ("nn_pair12_s39", "nn_s39")]
lines = src.replace("\r\n", "\n").split("\n")
out = []
for ln in lines:
    if ln.startswith("REM === Stack v5"):
        out.append("REM === Stack v6 (CPU, 14.11): stack v5 features + OOF scores of the six new-config nets (aux 1.0 tau 3: e12s3, e12s4, s36, s37, s38, s39;")
        out.append("REM     all trained WITHOUT the 32 feature files) -> LGB tr_stack6 (no pop_*). Then blends eq6_f32s (eq6_f32 + 2*stack6) and eq_n4s6. Resumable. ===")
        continue
    if ln.startswith("REM     -> blends eq_v6") or ln.startswith("REM     nn_pair12_s33; all trained"):
        continue
    if ln.startswith("set F9="):
        out.append(ln.replace("set F9=", "set F10=") + "," + ",".join(f"%FEATS%\\{b}" for _, b in new_feats))
        continue
    if ln.startswith("call :feat"):
        continue
    if ln.startswith("if exist runs\\tr_stack5"):
        for a, b in new_feats:
            out.append(f"call :feat {a} {b}")
        out.append("if exist runs\\tr_stack6\\submission.parquet (echo tr_stack6: already done) else (")
        out.append("  %PY% 03_train.py train --feats %F10% --data \"%DATA%\" --out runs\\tr_stack6 --no-pos %STACK_OPTS% --early 200 --threads 4 "
                   "--drop \"%STACK_DROP%\" > runs_tr_stack6.log 2>&1")
        out.append(")")
        b6 = ("runs\\nn_cv_e12s3_f32,runs\\nn_cv_e12s3_f32,runs\\nn_cv_e12s4_f32,runs\\nn_cv_e12s4_f32,runs\\nn_pair12_s36_f32,runs\\nn_pair12_s37_f32,"
              "runs\\nn_pair24_s38_f32,runs\\nn_pair12_s39_f32")
        out.append("if exist runs\\eq6_f32s\\submission.parquet (echo eq6_f32s: already done) else (")
        out.append(f"  if exist runs\\tr_stack6\\submission.parquet %PY% blend_eq.py --runs {b6},runs\\tr_stack6,runs\\tr_stack6 --data \"%DATA%\" --out runs\\eq6_f32s > runs_eq6_f32s.log 2>&1")
        out.append(")")
        out.append("echo DONE")
        out.append("goto :eof")
        out.append("")
        break
    out.append(ln)
i = lines.index(":feat")
out += lines[i:]
txt = nl.join(out)
open(os.path.join(d, "run_stack6_cpu.bat"), "wb").write(txt.encode("ascii"))
st = open(os.path.join(d, "start_stack5.bat"), "rb").read().decode("ascii").replace("stack5", "stack6").replace("11.11", "14.11")
open(os.path.join(d, "start_stack6.bat"), "wb").write(st.encode("ascii"))
print(txt)
