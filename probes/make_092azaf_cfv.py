"""22.11: H11 — CF-векторы товаров внутри сети (--cfv, 28_cfvec.py): дальние 3 эп., s21 и s22, флаги far_imlp + --cfv; против far_imlp / far_imlp_s22.
Порядок: '092azae' (R-pre s22) < '092azaf' < '092azag' < '092b'. Шаблон — 092azabf_far_shufhead.bat."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092azabf_far_shufhead.bat"), "rb").read().decode("ascii")
assert src.count("--aux-shuffle --seed 21") == 1

for task, run, seed in (("092azaf_far_cfv", "far_cfv", 21), ("092azag_far_cfv_s22", "far_cfv_s22", 22)):
    lines = src.split(CRLF)
    lines[1] = (f"REM 22.11 H11 CF item vectors inside the net (--cfv, 28_cfvec.py; SVD rank 64 of the covis graph per causal bucket), seed {seed}, "
                f"3 ep (~1.1 h); compare with far_imlp{'' if seed == 21 else '_s22'}; judge val2 q>0.9 + far val + j_far_trim.py + cfd_probe.py")
    lines[2] = r"if not exist D:\avitoTech\feats\cfv\P2.npz (echo features not ready >> runs_" + run + ".log & goto :eof)"
    body = CRLF.join(lines).replace("092azabf_far_shufhead", task).replace("far_shufhead", run)
    body = body.replace("--aux-shuffle --seed 21", f"--cfv --seed {seed}")
    assert "shuf" not in body and body.count(run) >= 9 and "--aux-pos 1.0 --aux-tau 3" in body and f"--cfv --seed {seed}" in body
    assert not [c for c in body if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in body) and "\n" not in body.replace(CRLF, "")
    p = os.path.join(T, task + ".bat")
    with open(p + ".tmp", "wb") as fh:
        fh.write(body.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(body)
