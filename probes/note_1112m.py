import os
c = r"D:\avitoTech\competition\CLAUDE.md"
x = open(c, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in x else "\n"
anchor = "## Правила работы"
note = ("**Вердикт по будущему намерению (12.11 11:20) — опровергнуто по заранее записанному порогу.** far_fut: val +0.0005 ± 0.0007, val2 все +0.0001 ± 0.0003, q>0.9 +0.0007 ± 0.0004; "
        "far_futl (без 5 ранних событий) 0.38512: val +0.0004, val2 +0.0001 / +0.0005; futl − fut ≈ 0 — дело не в «листал похожие после клика». Плотная цель о намерении ускоряет "
        "середину обучения, но потолок не поднимает; флаг `--aux-fut` оставлен. **Температура 3 подтверждена на обоих семействах:** far_htau3 − far_hn_e3 val2 +0.0007 ± 0.0003 "
        "(val +0.0004), far_tau1 = far_tau3 (val2 0.0000) → `--aux-tau 3` добавлен в ещё не начатые сиды 063 nn_cv_e12s3 и 064 nn_pair12_s36 (файлы снова CRLF); 0629 (e12s2) "
        "доучивается со старой tau 10. Сейчас считается 0618c far_tau3w1 (tau 3, вес головы ранкера 1.0)." + nl + nl)
i = x.index(anchor)
x = x[:i] + note + x[i:]
open(c + ".tmp", "w", encoding="utf-8", newline="").write(x)
os.replace(c + ".tmp", c)
print("ok")
