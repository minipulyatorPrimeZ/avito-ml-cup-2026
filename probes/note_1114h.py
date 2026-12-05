import os
d = r"D:\avitoTech\competition"
t1 = ("**14.11 свежесть сессии по эмбеддингу пользователя (D:/avitoTech/tmp/fresh_probe.py, поверх nn_pair12_s36, 13 614 лент).** "
      "fresh = cos(u, последние 5 событий) − cos(u, события 20–50); rec = то же для кандидата. Калибровка факт/ожидание по квартилям rec в терцилях fresh: "
      "все ячейки 0.97–1.04 (± 0.02–0.03), взаимодействия нет. Поправки поверх сети (b по половине): rec −0.0012 / −0.0012, rec×fresh −0.0006 / −0.0011 "
      "(знак b меняется между половинами — шум). Сеть уже различает свежие и старые интересы; post-hoc — ноль.")
t2 = "- Свежесть сессии по эмбеддингу пользователя (14.11): калибровка ровная, post-hoc ноль — не рычаг."
for fn, txt in (("CHRONICLE.md", t1), ("CLAUDE.md", t2)):
    c = os.path.join(d, fn)
    x = open(c, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in x else "\n"
    if fn == "CLAUDE.md":
        a = "## Исследовательский протокол (требование пользователя)"
        x = x.replace(a, txt + nl + nl + a)
    else:
        x += nl + txt + nl
    open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
    os.replace(c + ".tmp", c)
print("ok")
