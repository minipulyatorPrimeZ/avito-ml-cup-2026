import os
c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
note = ("**Свежие статистики из меток val — НОЛЬ (12.11, D:\avitoTech\tmp\val_fresh.py).** CTR товара по ленте дня 16 для кандидатов дня 18 (2 дня, как val → начало test): "
        "товар был кандидатом в день 16 у 9.5% кандидатов дня 18, из них кликали 1.7–5.6% (CTR 0.024–0.068 против 0.016) — то есть сигнал у ~0.2% кандидатов; поправка к "
        "nn_pair12_e12 с весом по другой половине пользователей: 0.0000 и −0.0011 ± 0.0006. Покрытие кандидатов test товарами из val 12.7%. Не используем." + nl + nl)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)
print("ok")
