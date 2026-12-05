"""23.11 H25: дистилляция ансамбля (идея из описания hivaze; инфраструктура своя — 27_teacher.py + --distill).
098aac — учитель T4 (4 ближние сети с башней без канала: s45, s47 pair; s46, s48 трансформеры; пул val 0.39445, +0.0024 к средней одиночной) на всём train.
098aad — ученик nn_pair12_imlp_kd_s76: рецепт s45 (pair + башня, без канала, 8 эп.) + --distill 1.0 (CE линейна по цели: клики + 1·учитель = 2·CE(0.5/0.5)).
Сравнение: s45 (0.39286), s47 (0.39152) — K (fable/i_judge.py), val. 098ad — продолжение far_d384_e6 (остановлена ради Muon / KD) в конце очереди."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"


def write(name, lines):
    body = CRLF.join(lines + [""])
    assert all(ord(c) < 128 for c in body) and not [c for c in body if ord(c) < 32 and c not in "\r\n"]
    p = os.path.join(T, name + ".bat")
    assert not os.path.exists(p)
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(name)


TEACH = r"D:\avitoTech\feats\teach_T4"
write("098aac_teach_T4", [
    "@echo off",
    "REM 23.11 H25 teacher T4 (s45, s47 pair; s46, s48 trans; no channel) on all train files",
    rf"if not exist {TEACH}\DONE (",
    rf"  %PY% 27_teacher.py --runs runs\nn_pair12_imlp_s45,runs\nn_pair12_imlp_s47,runs\nn_cv_imlp_s46,runs\nn_cv_imlp_s48 --out {TEACH} >> runs_teach_T4.log 2>&1",
    ")",
    rf"if exist {TEACH}\DONE echo done > tasks\098aac_teach_T4.done",
])
run = "nn_pair12_imlp_kd_s76"
write("098aad_" + run, [
    "@echo off",
    "REM 23.11 H25 student: s45 recipe (pair + tower, no channel, 8 ep) + --distill 1.0 to teacher T4; vs s45, s47 by K and val",
    rf"if not exist {TEACH}\DONE (echo teacher not ready >> runs_{run}.log & goto :eof)",
    rf"if not exist runs\{run}\submission.parquet (",
    rf"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\{run} --epochs 8 --seed 76 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train --arch pair --pair-cv --pair-topk 8 --pair-last 4 --distill 1.0 --distill-dir {TEACH} >> runs_{run}.log 2>&1".replace('\\"', '"'),
    ")",
    rf"if exist runs\{run}\submission.parquet echo done > tasks\098aad_{run}.done",
])
src = os.path.join(T, "098aa_far_d384_e6.bat")
body = open(src, "rb").read().decode("ascii")
old = r"echo done > tasks\098aa_far_d384_e6.done"
assert body.count(old) == 1
body = body.replace(old, r"echo done > tasks\098ad_far_d384_e6_resume.done")
p = os.path.join(T, "098ad_far_d384_e6_resume.bat")
assert not os.path.exists(p)
with open(p + ".tmp", "wb") as fh:
    fh.write(body.encode("ascii"))
os.replace(p + ".tmp", p)
print("098ad_far_d384_e6_resume")
