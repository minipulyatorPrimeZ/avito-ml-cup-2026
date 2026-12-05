"""19.11 вечер: 090 (pair 16 эп.) лучше 12 эп. (K +0.0004 / +0.0006 к s55 / s57, R и val в плюс) ->
второй сид pair на всех 512 файлах — 16 эп. (s68), ставится перед 093 (трансформер на всех файлах; его рецепт решается по 091 GELU).
094 (pair e12 на всех файлах) -> .bat.hold. CRLF, ASCII, атомарная запись."""
import os

T = r"D:\avitoTech\competition\tasks"
b = open(os.path.join(T, "089_nn_pair12_lead_e12_all_s61.bat"), "rb").read().decode("ascii")
lines = b.split("\r\n")
assert lines[1].startswith("REM ")
lines[1] = "REM 19.11 pair + tower + lead, 16 ep (090: e16 > e12 on K/R/val), all 512 files, seed 68 (~4.8 h): second all-files pair"
b = "\r\n".join(lines)
for a, c in (("--epochs 12 ", "--epochs 16 "), ("--seed 61 ", "--seed 68 "),
             ("089_nn_pair12_lead_e12_all_s61", "092b_nn_pair12_lead_e16_all_s68"), ("nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_all_s68")):
    assert a in b, a
    b = b.replace(a, c)
assert "s61" not in b and "tasks\\092b_nn_pair12_lead_e16_all_s68.done" in b
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in b)
p = os.path.join(T, "092b_nn_pair12_lead_e16_all_s68.bat")
assert not os.path.exists(p)
with open(p + ".tmp", "wb") as fh:
    fh.write(b.encode("ascii"))
os.replace(p + ".tmp", p)
old = os.path.join(T, "094_nn_pair12_lead_e12_all_s68.bat")
if os.path.exists(old):
    os.replace(old, old + ".hold")
print(b)
print(sorted(x for x in os.listdir(T) if x.startswith("09")))
