"""20.11 23:50: 092ay (продолжение 092, pair mt6k) прервана ради решающей проверки H15 на 6 эп. (092ab, 092ac); новое продолжение — 092az."""
import os

T = r"D:\avitoTech\competition\tasks"
src = open(os.path.join(T, "092ay_nn_pair12_lead_e12_mt6k_s66_resume.bat"), "rb").read().decode("ascii")
s = src.replace("REM 20.11 resume of 092", "REM 20.11 second resume of 092 (after H15 6-ep tests)")
assert s.count(r"echo done > tasks\092ay_nn_pair12_lead_e12_mt6k_s66_resume.done") == 1
s = s.replace(r"echo done > tasks\092ay_nn_pair12_lead_e12_mt6k_s66_resume.done", r"echo done > tasks\092az_nn_pair12_lead_e12_mt6k_s66_resume2.done")
s = s.rstrip("\r\n") + "\r\n" + r"if exist runs\nn_pair12_lead_e12_mt6k_s66\submission.parquet echo done > tasks\092ay_nn_pair12_lead_e12_mt6k_s66_resume.done" + "\r\n"
assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace("\r\n", "")
p = os.path.join(T, "092az_nn_pair12_lead_e12_mt6k_s66_resume2.bat")
with open(p + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(p + ".tmp", p)
print(s)
