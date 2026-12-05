import os
p = os.path.join("D:" + os.sep, "avitoTech", "competition", "CHRONICLE.md")
s = open(p, "rb").read().decode("utf-8")
add = ("\n**23.11 21:52: порядок очереди изменён — лестница масштаба первой.** HL-1 (098a, pair d256 e12) шла 9.4 шага/с (процессор и диск делят исследователи) — ~9 ч вместо 5; "
       "ответ про аренду важнее (в чате: «железо решает», модель из топ-20 на M1 учится 45–130 суток). 098a переименована в .bat.hold, процесс остановлен "
       "(исполнитель: «The batch file cannot be found», задача завершена без .done), last.pt 21:42 сохранён. Очередь: 098aa far_d384_e6 (старт 21:52) → 098ab far_d512_e6 → "
       "098ac_nn_pair12_lead_d256_e12_s75_resume (та же команда, продолжение с last.pt).\n")
assert "23.11 21:52" not in s
s = s.rstrip("\n") + "\n" + add
assert not [c for c in s if ord(c) < 32 and c not in "\n\r"]
open(p + ".tmp", "wb").write(s.encode("utf-8")); os.replace(p + ".tmp", p); print("ok")
