import os
c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
note = ("**Бустинг: найдена настоящая причина слабости на новых товарах (12.11).** tr_gb3_pal (приор + PAL) 0.37517 — приор и под PAL −0.0004, т.е. смешение с ранкером не главное. "
        "Статистики extra1 (item_*, user_*, ucat_*) для строк train считаются по остальным 15/16 train, ВКЛЮЧАЯ дни после строки: у строк обучения товар известен у 93% кандидатов "
        "против 65% на val, «кликали» (item_y > 0) 40% против 19%. Бустинг учится в мире знакомых товаров. Исправление как у istat в сетях: `24_istlag_feats.py` → feats\istlag "
        "(il_n, il_y, il_ctr, il_seen, il_un, il_uctr, il_win, il_ctr_z, il_ctr_rk; строки дней 0–4 без статистики, 5–8 — дни 0–4, 11–13 — дни 0–8; val/test — весь train). "
        "Покрытие: train 0.350, val 0.651, test 0.536. Прогоны tr_gb4 (без item/user/ucat из extra1, + istlag) и tr_gb4p (+ cprior), D:\avitoTech\tmp\run_gb4.py; база tr_cvonly 0.37753." + nl + nl)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)
print("ok")
