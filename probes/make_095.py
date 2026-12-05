"""19.11 вечер: 095 — второй ближний сид pair 16 эп. с каналом (s69): подтверждение e16 двумя сидами (порог K 0.0005) и член ансамбля."""
import os

T = r"D:\avitoTech\competition\tasks"
b = open(os.path.join(T, "090_nn_pair12_lead_e16_s64.bat"), "rb").read().decode("ascii")
lines = b.split("\r\n")
assert lines[1].startswith("REM ")
lines[1] = "REM 19.11 near pair + tower + lead, 16 ep, seed 69 (~4.3 h): second e16 seed (judge K/R vs s55, s57 together with s64), ensemble member"
b = "\r\n".join(lines)
for a, c in (("--seed 64 ", "--seed 69 "), ("090_nn_pair12_lead_e16_s64", "095_nn_pair12_lead_e16_s69"), ("nn_pair12_lead_e16_s64", "nn_pair12_lead_e16_s69")):
    assert a in b, a
    b = b.replace(a, c)
left = [x for x in ("s64", "seed 64") if x in "\r\n".join(b.split("\r\n")[2:])]
assert not left, left
assert "--exclude-dir" in b and "--epochs 16" in b
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in b)
p = os.path.join(T, "095_nn_pair12_lead_e16_s69.bat")
assert not os.path.exists(p)
with open(p + ".tmp", "wb") as fh:
    fh.write(b.encode("ascii"))
os.replace(p + ".tmp", p)
print(b)
print(sorted(x for x in os.listdir(T) if x.startswith("09")))
