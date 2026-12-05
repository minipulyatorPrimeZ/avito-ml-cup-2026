"""22.11 01:05: запущен исследователь (Opus 5.5) — персональный выбор внутри категории. -> CHRONICLE, CORE_BRIEF."""
import os

C = r"D:\avitoTech\competition"


def rw(name, add):
    p = os.path.join(C, name)
    raw = open(p, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n").rstrip("\n") + add + "\n"
    assert not [c for c in s if ord(c) < 32 and c != "\n"]
    if crlf:
        s = s.replace("\n", "\r\n")
    with open(p + ".tmp", "wb") as fh:
        fh.write(s.encode("utf-8"))
    os.replace(p + ".tmp", p)
    print("ok", name)


rw("CHRONICLE.md", "\n\n**22.11 01:05: по решению пользователя запущен исследователь (Opus 5.5) — «персональный выбор внутри категории: что ранкер знает, "
   "а мы нет»** (`agents" + chr(92) + "TASK_RESEARCH_2211_withincat.md`; отчёт — `agents" + chr(92) + "REPORT_2211_research_withincat.md`): анатомия ошибок "
   "ансамбля внутри категории на val, локализация остатка ранкера (0.011 нат/клик), 2–4 идеи с рецептом GPU-теста. На диске D свободно ~17 ГБ — агенту кэши ≤ 2 ГБ.")
rw(os.path.join("agents", "CORE_BRIEF.md"), "\n- **22.11 исследователь (Opus 5.5):** персональный выбор внутри категории — `TASK_RESEARCH_2211_withincat.md`, "
   "отчёт `REPORT_2211_research_withincat.md`.\n")
