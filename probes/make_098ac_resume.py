"""23.11: HL-1 (098a, pair d256 e12) остановлена ради лестницы масштаба; продолжение с last.pt — новая задача 098ac (после 098aa, 098ab)."""
import os

T = r"D:\avitoTech\competition\tasks"
src = os.path.join(T, "098a_nn_pair12_lead_d256_e12_s75.bat.hold")
body = open(src, "rb").read().decode("ascii")
old = r"echo done > tasks\098a_nn_pair12_lead_d256_e12_s75.done"
new = r"echo done > tasks\098ac_nn_pair12_lead_d256_e12_s75_resume.done"
assert body.count(old) == 1
body = body.replace(old, new).replace("REM 22.11 HL-1", "REM 23.11 resume of 098a (stopped for the scale ladder) | 22.11 HL-1")
assert "--restart" not in body
assert all(ord(c) < 128 for c in body) and "\n" not in body.replace("\r\n", "")
p = os.path.join(T, "098ac_nn_pair12_lead_d256_e12_s75_resume.bat")
assert not os.path.exists(p)
with open(p + ".tmp", "wb") as fh:
    fh.write(body.encode("ascii"))
os.replace(p + ".tmp", p)
print("ok", os.path.basename(p))
