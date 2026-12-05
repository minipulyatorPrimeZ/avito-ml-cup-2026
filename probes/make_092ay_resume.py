"""20.11 ~22:00: 092 (pair mt6k, H07, шлифовка) прервана ради тестов H15 (092a, 092aa); продолжение с last.pt — задача 092ay
(после 092a/092aa и места 092ab..092ax для продолжений H15, до 092b). Пишет .done и за себя, и за 092."""
import os

T = r"D:\avitoTech\competition\tasks"
src = open(os.path.join(T, "092_nn_pair12_lead_e12_mt6k_s66.bat"), "rb").read().decode("ascii")
lines = src.split("\r\n")
lines[1] = "REM 20.11 resume of 092 (pair mt6k s66, H07) after H15 retriever tests; continues from last.pt; marks both 092ay and 092 done"
body = "\r\n".join(lines[2:])
old_done = r"echo done > tasks\092_nn_pair12_lead_e12_mt6k_s66.done"
assert body.count(old_done) == 1
body = body.replace(old_done, r"echo done > tasks\092ay_nn_pair12_lead_e12_mt6k_s66_resume.done")
body = body.rstrip("\r\n") + "\r\n" + r"if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092_nn_pair12_lead_e12_mt6k_s66.done" + "\r\n"
s = "\r\n".join(lines[:2]) + "\r\n" + body
assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace("\r\n", "")
p = os.path.join(T, "092ay_nn_pair12_lead_e12_mt6k_s66_resume.bat")
with open(p + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(p + ".tmp", p)
print(s)
