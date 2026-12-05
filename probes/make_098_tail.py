"""23.11 (лимит токенов до среды): ещё 2 ученика T4 и итоговая задача судей -> runs_judge_summary_2311.log.
098aae nn_cv_imlp_kd_s77 — трансформер (рецепт s46, 12 эп.) + --distill 1.0 (T4); 098aaf nn_pair12_lead_kd_e12_s78 — pair с каналом (рецепт s55, 12 эп.) + --distill 1.0 (T4).
098zz_judge_summary — Muon (Kt, val, val2) и ученики (K, R, val) одним логом."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
TEACH = r"D:\avitoTech\feats\teach_T4"
BASE = r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train"


def write(name, lines):
    body = CRLF.join(lines + [""])
    assert all(ord(c) < 128 for c in body) and not [c for c in body if ord(c) < 32 and c not in "\r\n"]
    p = os.path.join(T, name + ".bat")
    assert not os.path.exists(p)
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(name)


for pre, run, extra, note in (
        ("098aae", "nn_cv_imlp_kd_s77", "--epochs 12 --seed 77", "trans s46 recipe + distill T4; vs s46, s48"),
        ("098aaf", "nn_pair12_lead_kd_e12_s78", r"--epochs 12 --seed 78 --lead --lead-dir D:\avitoTech\feats\lead_rnd --arch pair --pair-cv --pair-topk 8 --pair-last 4",
         "pair + channel s55 recipe + distill T4; vs s55, s57 (R)")):
    write(f"{pre}_{run}", [
        "@echo off",
        f"REM 23.11 H25 student: {note}",
        rf"if not exist {TEACH}\DONE (echo teacher not ready >> runs_{run}.log & goto :eof)",
        rf"if not exist runs\{run}\submission.parquet (",
        f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {extra} {BASE} --distill 1.0 --distill-dir {TEACH} >> runs_{run}.log 2>&1',
        ")",
        rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done",
    ])

LOG = "runs_judge_summary_2311.log"
J = r"D:\avitoTech\tmp\j_far_trim.py"
I = r"D:\avitoTech\tmp\fable\i_judge.py"
L = ["@echo off", "REM 23.11 judges for H24 (Muon) and H25 (distillation) -> one summary log", "set PYTHONIOENCODING=utf-8",
     f"echo ==== H24 Muon vs far_imlp_e6 ==== >> {LOG}"]
for m in ("far_muon_e6", "far_muon_lr1_e6"):
    L += [rf"if exist runs\{m}\val2_pred_v3.parquet (", f"  echo --- {m} >> {LOG}", f"  %PY% {J} {m} far_imlp_e6 >> {LOG} 2>&1",
          f"  %PY% paired_v2.py {m}:far_imlp_e6 >> {LOG} 2>&1", ")"]
L.append(f"echo ==== H25 students vs references (K, R, val) ==== >> {LOG}")
for st, refs in (("nn_pair12_imlp_kd_s76", ("nn_pair12_imlp_s45", "nn_pair12_imlp_s47")), ("nn_cv_imlp_kd_s77", ("nn_cv_imlp_s46", "nn_cv_imlp_s48")),
                 ("nn_pair12_lead_kd_e12_s78", ("nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57"))):
    L += [rf"if exist runs\{st}\submission.parquet (", f"  echo --- {st} >> {LOG}"]
    for r in refs:
        L += [f"  %PY% {I} {st} {r} >> {LOG} 2>&1", f"  %PY% paired_v2.py {st}:{r} >> {LOG} 2>&1"]
    L.append(")")
L += [f"echo ==== end >> {LOG}", r"echo done > tasks\098zz_judge_summary.done"]
write("098zz_judge_summary", L)
