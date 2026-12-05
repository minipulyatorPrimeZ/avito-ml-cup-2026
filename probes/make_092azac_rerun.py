"""21.11: 092aza (pair e16 + канал + учитель-отборщик, s71) — last.pt оказался нулями после отключения 09:33; файлы отложены
в runs\\nn_pair12_lead_ret_e16_s71\\stale_0933. Перезапуск с нуля — задача 092azac (после пилота LUPI 092azaa/092azab, до 092azb_).
Пишет .done и за себя, и за 092aza."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092aza_nn_pair12_lead_ret_e16_s71.bat"), "rb").read().decode("ascii")
lines = src.split(CRLF)
lines[1] = (r"REM 21.11 rerun of 092aza (pair e16 + lead + retriever teacher, s71) from scratch: its last.pt was zeros after the 09:33 power cut "
            r"(stale files in runs\nn_pair12_lead_ret_e16_s71\stale_0933); marks both 092azac and 092aza done")
body = CRLF.join(lines[2:])
old = r"echo done > tasks\092aza_nn_pair12_lead_ret_e16_s71.done"
assert body.count(old) == 1
body = body.replace(old, r"echo done > tasks\092azac_nn_pair12_lead_ret_e16_s71_rerun.done")
body = body.rstrip(CRLF) + CRLF + r"if exist runs\nn_pair12_lead_ret_e16_s71\submission.parquet echo done > tasks\092aza_nn_pair12_lead_ret_e16_s71.done" + CRLF
s = CRLF.join(lines[:2]) + CRLF + body
assert not [c for c in s if ord(c) < 32 and c not in CRLF] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
assert (chr(92) + "r" + chr(92) + "n") not in s
p = os.path.join(T, "092azac_nn_pair12_lead_ret_e16_s71_rerun.bat")
with open(p + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(p + ".tmp", p)
print(s)
