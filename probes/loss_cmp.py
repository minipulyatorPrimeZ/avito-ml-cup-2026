"""Train-loss по эпохам из логов runs_<имя>.log (среднее записанных значений loss внутри эпохи).
  python loss_cmp.py far_cv_e6 far_hn_d192_e6 ..."""
import re
import sys

import numpy as np

pat = re.compile(r"эп (\d+)/(\d+) .*?шаг (\d+)/(\d+)~? loss ([0-9.]+) lr ([0-9.e+-]+)")


def load(name):
    d = {}
    with open(rf"D:\avitoTech\competition\runs_{name}.log", encoding="utf-8", errors="replace") as f:
        for line in f:
            for part in line.split("\r"):
                m = pat.search(part)
                if m:
                    d[int(m.group(3))] = (int(m.group(1)), float(m.group(5)))     # после рестарта — последняя запись шага
    s = np.array(sorted(d))
    return s, np.array([d[x][0] for x in s]), np.array([d[x][1] for x in s])


for name in sys.argv[1:]:
    try:
        s, e, l = load(name)
    except FileNotFoundError:
        print(f"{name:20s} нет лога")
        continue
    if len(s) == 0:
        print(f"{name:20s} нет строк loss")
        continue
    out = [f"{name:20s} шагов {s.max():6d}:"]
    for k in range(1, e.max() + 1):
        m = e == k
        if m.any():
            out.append(f"{l[m].mean():.4f}")
    print(" ".join(out), flush=True)
