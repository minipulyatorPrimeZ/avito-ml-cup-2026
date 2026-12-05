"""20.11 вечер: паблик eq_L8g −0.0008 при val +0.0007 -> решение GELU для трансформера на всех файлах откладываем до паблика эмуляции.
093_nn_cv_lead_gelu_all_s67 -> 096_... (после 095, старт ~11:30 21.11); 093 GELU -> .bat.hold.
097_nn_cv_lead_gelu_s70: второй сид ближнего GELU (как 091, seed 70) — судья K/R по двум сидам."""
import os

T = r"D:\avitoTech\competition\tasks"


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"]
    assert all(ord(c) < 128 for c in s)
    assert "\n" not in s.replace("\r\n", "")
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


src = os.path.join(T, "093_nn_cv_lead_gelu_all_s67.bat")
b = open(src, "rb").read().decode("ascii")
assert b.count(r"tasks\093_nn_cv_lead_gelu_all_s67.done") == 1
b96 = b.replace(r"tasks\093_nn_cv_lead_gelu_all_s67.done", r"tasks\096_nn_cv_lead_gelu_all_s67.done")
b96 = b96.replace("REM 20.11 transformer", "REM 20.11 (moved after 095; GELU vs ReLU decided by public emulation before start) transformer")
write(os.path.join(T, "096_nn_cv_lead_gelu_all_s67.bat"), b96)
os.replace(src, src + ".hold")

src91 = os.path.join(T, "091_nn_cv_lead_gelu_s65.bat")
b = open(src91, "rb").read().decode("ascii")
lines = b.split("\r\n")
lines[1] = "REM 20.11 near transformer + tower + lead, GELU, second seed 70 (~4.5 h); judge K/R vs s65 + ReLU seeds s50, s54, s56"
body = "\r\n".join(lines[2:])
n = body.count("nn_cv_lead_gelu_s65")
assert n == 7, n
body = body.replace("091_nn_cv_lead_gelu_s65", "097_nn_cv_lead_gelu_s70").replace("nn_cv_lead_gelu_s65", "nn_cv_lead_gelu_s70")
assert body.count("--seed 65") == 1
body = body.replace("--seed 65", "--seed 70")
assert "s65" not in body and "091_" not in body
write(os.path.join(T, "097_nn_cv_lead_gelu_s70.bat"), "\r\n".join(lines[:2]) + "\r\n" + body)
