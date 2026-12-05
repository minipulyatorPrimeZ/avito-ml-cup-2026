"""19.11: pair с каналом и башней, 16 эпох (тренд K: e8 → e12 +0.0012/+0.0016, насыщения не видно). Шаблон — 088j (e12, s57).
Судья: K (i_judge.py) против s55, s57 (e12) — OOF 32 файлов (--exclude-dir). CRLF, ASCII."""
import os

T = r"D:\avitoTech\competition\tasks"
src = os.path.join(T, "088j_nn_pair12_lead_e12_s57.bat")
b = open(src, "rb").read().decode("ascii")
nm, run = "090_nn_pair12_lead_e16_s64", "nn_pair12_lead_e16_s64"
assert b.count("--epochs 12 --seed 57") == 1
b = b.replace("--epochs 12 --seed 57", "--epochs 16 --seed 64").replace("nn_pair12_lead_e12_s57", run).replace("088j_" + run, nm)
b = b.replace("REM 17.11 near pair + tower + lead, 12 ep (~3.1 h), seed 57: second 12-epoch pair", "REM 19.11 near pair + tower + lead, 16 ep (~4.2 h), seed 64: does pair keep gaining past 12 ep")
assert ("tasks\\" + nm + ".done") in b and "--epochs 16 --seed 64" in b, b
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in b)
p = os.path.join(T, nm + ".bat")
assert not os.path.exists(p)
with open(p + ".tmp", "wb") as fh:
    fh.write(b.encode("ascii"))
os.replace(p + ".tmp", p)
print(b)
