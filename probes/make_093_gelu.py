"""20.11: 093 (transformer on all 512 files, s67) -> GELU recipe (091 s65: K +0.0006, val +0.0017 vs mean of s50/s54/s56).
Old task -> .bat.hold; new task 093_nn_cv_lead_gelu_all_s67.bat (same seed, --act gelu, new run folder)."""
import os

T = r"D:\avitoTech\competition\tasks"
old = os.path.join(T, "093_nn_cv_lead_all_s67.bat")
new = os.path.join(T, "093_nn_cv_lead_gelu_all_s67.bat")
b = open(old, "rb").read().decode("ascii")
lines = b.split("\r\n")
lines[1] = "REM 20.11 transformer + tower + lead, GELU (091 s65 better: K +0.0006, val +0.0017), 12 ep, all 512 files, seed 67 (~4.2 h)"
body = "\r\n".join(lines[2:])
assert body.count("nn_cv_lead_all_s67") == 7, body.count("nn_cv_lead_all_s67")
body = body.replace("nn_cv_lead_all_s67", "nn_cv_lead_gelu_all_s67")
body = body.replace("--fp32-sim --lead", "--fp32-sim --act gelu --lead")
assert body.count("--act gelu") == 1
body = body.replace(r"tasks\093_nn_cv_lead_gelu_all_s67.done", r"tasks\093_nn_cv_lead_gelu_all_s67.done")
s = "\r\n".join(lines[:2]) + "\r\n" + body
assert not [c for c in s if ord(c) < 32 and c not in "\r\n"]
assert all(ord(c) < 128 for c in s)
assert "\n" not in s.replace("\r\n", "")
with open(new + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(new + ".tmp", new)
os.replace(old, old + ".hold")
print(s)
