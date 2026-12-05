"""21.11: H16 LUPI, пилот «объяснение шума» — учитель с привилегированным входом (--fut-in: max cos кандидата с событиями
пользователя после ленты, только при обучении, день следующей ленты <= 8), оценка без входа (нули) = x-часть учителя.
Дальние 3 эп., сиды 21 / 22, база far_imlp s21 / s22 / s23. Встают после 092azb (идёт) — '092azaa' < '092azab' < '092azb_',
092azb уже запущена, так что исполнитель возьмёт их следующими. Шаблон — 092a_far_ret.bat (far_imlp + флаги отборщика)."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092a_far_ret.bat"), "rb").read().decode("ascii")
_b = CRLF.join(src.split(CRLF)[2:])
assert _b.count("--aux-ret 0.5 --ret-feat") == 1 and _b.count("--seed 21") == 1


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
    assert "\\r\\n" not in s
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


for task, run, seed in [("092azaa_far_futin", "far_futin", 21), ("092azab_far_futin_s22", "far_futin_s22", 22)]:
    lines = src.split(CRLF)
    lines[1] = (f"REM 21.11 H16 LUPI pilot: privileged input --fut-in (max cos to user events after the feed, train only, next feed day <= 8), "
                f"evaluated without it; far pair + tower, 3 ep, seed {seed} (~1.1 h); base far_imlp s21/s22/s23; judge cfd_probe.py")
    body = CRLF.join(lines[2:])
    body = body.replace("092a_far_ret", task).replace(r"runs\far_ret", "runs\\" + run).replace("runs_far_ret.log", f"runs_{run}.log")
    body = body.replace("--aux-ret 0.5 --ret-feat", "--fut-in").replace("--seed 21", f"--seed {seed}")
    cv = r"if not exist D:\avitoTech\feats\covis_pair\DONE"
    assert body.count(cv) == 1
    body = body.replace(cv, r"if not exist D:\avitoTech\feats\fut\DONE (echo features not ready >> runs_" + run + ".log & goto :eof)" + CRLF + cv)
    assert body.count(run) >= 9 and "far_ret" not in body and "--fut-in" in body, body
    write(os.path.join(T, task + ".bat"), CRLF.join(lines[:2]) + CRLF + body)
