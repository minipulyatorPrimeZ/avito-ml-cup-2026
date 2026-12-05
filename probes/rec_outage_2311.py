"""23.11: запись об отключениях света 22.11 22:41 и 23.11 02:02 (CLAUDE.md, CHRONICLE.md)."""
import os

ROOT = r"D:\avitoTech\competition"


def upd(name, fn):
    p = os.path.join(ROOT, name)
    s = open(p, "rb").read().decode("utf-8")
    s2 = fn(s)
    assert s2 != s
    assert not [c for c in s2 if ord(c) < 32 and c not in "\n\r"]
    open(p + ".tmp", "wb").write(s2.encode("utf-8"))
    os.replace(p + ".tmp", p)
    print("ok", name)


OLD = "20.11 09:57 и 10:32 — очередь стояла ~23 ч, никто не заметил)."
NEW = "20.11 09:57 и 10:32 — очередь стояла ~23 ч, никто не заметил; 22.11 22:41 и 23.11 02:02 — очередь стояла ~22 ч)."


def claude(s):
    assert s.count(OLD) == 1, s.count(OLD)
    return s.replace(OLD, NEW)


CHR = """
**23.11 20:50: отключения света 22.11 ~22:41 и 23.11 02:02 — GPU простоял ~22 ч.** 096 nn_cv_lead_all_s67 оборвалась на 12-й эпохе (шаг 272 600 из 325 900); после загрузки 22.11 22:42 очередь никто не перезапустил, 23.11 02:02 — второе отключение, компьютер включён 20:41. last.pt (шаг 272 305) и last_prev.pt читаются; очередь перезапущена 20:47 (run_night32), 096 продолжила с шага 272 305. Дальше 098a HL-1 pair d256 e12 (~5 ч), 098b HL-2 pair e24 (~6.4 ч), 098c HL-3 трансформер e16 (~6 ч) — до ~24.11 15:00.
"""


def chron(s):
    assert "23.11 20:50" not in s
    return s.rstrip("\n") + "\n" + CHR


upd("CLAUDE.md", claude)
upd("CHRONICLE.md", chron)
