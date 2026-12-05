"""21.11 11:40: 092azb (трансформер + канал + учитель-отборщик, s72) прервана ради пилота LUPI (092azaa, 092azab); продолжение с last.pt —
задача 092azabb (после пилота, до перезапуска pair 092azac): '092azab_' < '092azabb' < '092azac'. Пишет .done и за себя, и за 092azb."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092azb_nn_cv_lead_ret_s72.bat"), "rb").read().decode("ascii")
lines = src.split(CRLF)
lines[1] = "REM 21.11 resume of 092azb (transformer ReLU + lead + retriever teacher, s72) after LUPI pilot; continues from last.pt; marks both done"
body = CRLF.join(lines[2:])
old = r"echo done > tasks\092azb_nn_cv_lead_ret_s72.done"
assert body.count(old) == 1
body = body.replace(old, r"echo done > tasks\092azabb_nn_cv_lead_ret_s72_resume.done")
body = body.rstrip(CRLF) + CRLF + r"if exist runs\nn_cv_lead_ret_s72\submission.parquet echo done > tasks\092azb_nn_cv_lead_ret_s72.done" + CRLF
s = CRLF.join(lines[:2]) + CRLF + body
assert not [c for c in s if ord(c) < 32 and c not in CRLF] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
assert (chr(92) + "r" + chr(92) + "n") not in s and "--restart" not in s
p = os.path.join(T, "092azabb_nn_cv_lead_ret_s72_resume.bat")
with open(p + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(p + ".tmp", p)
print(s)
