"""21.11: H19 — голова ранкера с целью ВНУТРИ категорий (--aux-wcat 1.0, тот же выход головы, tau 3), дальние 3 эп., сиды 21 / 22,
и контроль механизма — та же сеть БЕЗ головы ранкера (s21). База far_imlp s21 / s22 / s23; судья cfd_probe.py.
Порядок: '092azabb_' (идёт) < '092azabc' (wcat s21) < '092azabd' (без головы) < '092azabe' (wcat s22) < '092azac'.
Шаблон — 092azaa_far_futin.bat (с шагами предсказаний val2 / val3 для судьи)."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092azaa_far_futin.bat"), "rb").read().decode("ascii")
FUTCHK = r"if not exist D:\avitoTech\feats\fut\DONE (echo features not ready >> runs_far_futin.log & goto :eof)" + CRLF
assert src.count(FUTCHK) == 1 and src.count("--fut-in --seed 21") == 1 and src.count("--aux-pos 1.0 --aux-tau 3 ") == 1


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
    assert (chr(92) + "r" + chr(92) + "n") not in s
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


JOBS = [
    ("092azabc_far_wcat", "far_wcat", 21, "--aux-wcat 1.0", True,
     "REM 21.11 H19: ranker head also trained WITHIN (feed, category) groups (--aux-wcat 1.0, same head output, tau 3): dense target where we "
     "lose most (order inside category); far pair + tower, 3 ep, seed 21 (~1.1 h); base far_imlp s21/s22/s23; judge cfd_probe.py"),
    ("092azabd_far_nohead", "far_nohead", 21, "", False,
     "REM 21.11 control for H19: same far net WITHOUT the ranker head, seed 21, 3 ep (~1.1 h): value of the head in todays setup "
     "(+0.0056 val when introduced, before covis/istat/pair/tower); base far_imlp s21/s22/s23"),
    ("092azabe_far_wcat_s22", "far_wcat_s22", 22, "--aux-wcat 1.0", True,
     "REM 21.11 H19 second seed: --aux-wcat 1.0, far pair + tower, 3 ep, seed 22 (~1.1 h); base far_imlp s21/s22/s23; judge cfd_probe.py"),
]
for task, run, seed, flag, head, rem in JOBS:
    lines = src.split(CRLF)
    lines[1] = rem
    body = CRLF.join(lines[2:]).replace(FUTCHK, "")
    body = body.replace("092azaa_far_futin", task).replace("far_futin", run)
    body = body.replace("--fut-in --seed 21", (flag + " " if flag else "") + f"--seed {seed}")
    if not head:
        body = body.replace("--aux-pos 1.0 --aux-tau 3 ", "")
    assert "futin" not in body and "fut-in" not in body and body.count(run) >= 9, body
    assert ("--aux-pos 1.0 --aux-tau 3" in body) == head and (body.count("--aux-wcat 1.0") == (1 if flag else 0))
    write(os.path.join(T, task + ".bat"), CRLF.join(lines[:2]) + CRLF + body)
