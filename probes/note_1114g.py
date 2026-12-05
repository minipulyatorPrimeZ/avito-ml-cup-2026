import os
d = r"D:\avitoTech\competition"
for fn, txt in (("CHRONICLE.md", "**14.11 модели друга (D:/avitoTech/friend, только train, тот же тип — трансформер d128, голова ранкера 0.3, 12 эп.; D:/avitoTech/tmp/friend_eval.py).** "
                 "val: n5_all_e12 0.39033, n5_stale_e12 0.39058, n5_cv_e12 0.38824, их бленд 0.39094 (наши e12s4 0.39157, s36 0.39168, eq_n4 0.39289). "
                 "corr z с нашими 0.935–0.950, бленда друга с eq_n4 0.972. Бленд eq_n4 + бленд друга: +0.0002 ± 0.0003; с двойным весом +0.0004 ± 0.0004; "
                 "+ 3 его сети −0.0003…0.0000 — ноль. Независимо построенный трансформер на тех же входах сходится к тем же предсказаниям: ещё одно "
                 "подтверждение потолка информации входов."),
                ("CLAUDE.md", "- **Модели друга (14.11):** тот же тип, val 0.388–0.391, corr с нашими 0.94–0.95; бленд с eq_n4 +0.0002…+0.0004 (≤ 1σ) — ноль.")):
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
