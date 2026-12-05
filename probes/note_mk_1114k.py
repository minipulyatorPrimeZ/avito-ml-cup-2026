import os

d = r"D:\avitoTech\competition"
t1 = ("**14.11 ещё три пробы.** (1) Артефакт порядка индексов (idx_order_probe.py): на val NDCG при сортировке по embedding_idx / item_id / порядку строк "
      "0.288–0.290 = случайно (0.2904); в train Спирмен(pos, embedding_idx) −0.0002 — порядок показа в val/test не восстановить, данные чистые. "
      "(2) CF через два шага (cf2hop_probe.py, индекс P3, поверх nn_pair12_s36): кандидатов в индексе без прямой связи 41% (36% позитивов), у 89% из них есть "
      "двухшаговая связь; факт/ожидание по корзинам s2: 0.94 / 1.00 / 1.05 / 1.03 (± 0.024), без связи вообще 0.915 — слабый недоучёт (~2.6σ); поправка поверх сети "
      "+0.0003 / −0.0005 — ноль; внутри сети ожидание ~+0.0005 при часах CPU на признаки — не делаем. (3) Финальные сети на всех 512 файлах train: задачи "
      "078 nn_cv_all_s43 (трансформер 12 эп.) и 079 nn_pair12_all_s44 (pair 8 эп.), fp32-sim, без --exclude-dir.")
t2 = "- Порядок индексов эмбеддингов (артефакт) — нет; CF через два шага — калибровка 0.94→1.04, поверх сети 0 (14.11)."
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
D = os.path.join(d, "tasks")
for t, n, seed, extra, ep, c in (
        ("078_nn_cv_all_s43", "nn_cv_all_s43", 43, "", 12, "14.11 final member: transformer, current config + fp32-sim, ALL 512 train files (no OOF exclusion)"),
        ("079_nn_pair12_all_s44", "nn_pair12_all_s44", 44, "--arch pair --pair-cv --pair-topk 8 --pair-last 4 ", 8,
         "14.11 final member: pair 8+4, current config + fp32-sim, ALL 512 train files (no OOF exclusion)")):
    T = ("@echo off\r\n"
         f"REM {c}\r\n"
         f"if not exist runs\\{n}\\submission.parquet (\r\n"
         f"  %PY% nn_rank.py train --data \"%DATA%\" --out runs\\{n} --aux-pos 1.0 --aux-tau 3 --epochs {ep} --eval-every 15000 --seed {seed} "
         f"--ema 0.999 --istat --covis --hist-norm {extra}--fp32-sim >> runs_{n}.log 2>&1\r\n"
         ")\r\n"
         f"if exist runs\\{n}\\submission.parquet echo done > tasks\\{t}.done\r\n")
    open(os.path.join(D, t + ".bat"), "wb").write(T.encode("ascii"))
print("ok")
