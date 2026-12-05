import os
c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
assert x.count(anchor) == 1
note = ("**Очередь GPU 11.11 вечер.** Кривые ближних сетей — плато, не переобучение: pair12_e12 0.3894 уже на шаге 150 тыс. (~6.5 эп.), "
        "трансформер растёт до конца (e8 0.3882 → e12 0.3898). Поэтому сиды pair учим 8 эпох (~2.3 ч), трансформеры 12. Задача 061 pair12_e16 "
        "снята (`.hold`). Порядок: 060 nn_pair24_s34 (идёт) → 0605 far_pjit12 (`--pair-jit`) → 0606 far_pw12 (`--pair-w 2`, MLP пары шире "
        "в 2 раза; база far_ptc12 0.3837, train-loss 5.5696) → 061b nn_pair12_e8_s35 → 062 продолжение nn_cv_e12s2 → 063 nn_cv_e12s3 (seed 20) "
        "→ 064 nn_pair12_s36 (8 эп.)." + nl + nl)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)
print("ok")
