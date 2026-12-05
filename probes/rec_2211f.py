"""22.11 02:30: H11 — векторы построены (P1, P2), проверка до GPU, --cfv в nn_rank.py, задачи 092azaf / 092azag. -> CHRONICLE, HYPOTHESES, CLAUDE.md."""
import os
C = r"D:\avitoTech\competition"
BS = chr(92)


def rw(name, fn):
    p = os.path.join(C, name)
    raw = open(p, "rb").read().decode("utf-8"); crlf = "\r\n" in raw
    s = fn(raw.replace("\r\n", "\n"))
    assert not [c for c in s if ord(c) < 32 and c != "\n"]
    if crlf:
        s = s.replace("\n", "\r\n")
    open(p + ".tmp", "wb").write(s.encode("utf-8")); os.replace(p + ".tmp", p); print("ok", name)


CH = ("\n\n**22.11 02:30: H11 — векторы и проверка до GPU (`D:" + BS + "avitoTech" + BS + "tmp" + BS + "cfv_probe.py`, лог `runs_28_cfvec.log`).** P1: 14.6 млн товаров "
      "(≥ 3 пользователей) из 61.5 млн, 102 млн пар, 2.1 ГБ; P2: 22.4 млн из 79.7 млн, 177 млн пар, 3.2 ГБ; P3 не строил (нужна только ближним сетям; диск — "
      "свободно 12 ГБ). Спектр нормированной матрицы плоский (0.99, 0.86 … 0.66 на 64-м), доля собственного сходства товара, объяснённая рангом 64, ≈ 0 — "
      "векторы ловят грубую глобальную структуру, не локальное соседство covis. Дальний val, корзина P2: вектор у 34% кандидатов и 39% позитивов (у 17% "
      "позитивов — без covis-связи); AUC внутри ленты max cos CF с историей 0.567 (без covis-связи 0.543, со связью 0.515; среднее по 30 последним 0.58 / 0.56 / 0.54) "
      "против 0.687 / 0.677 у скора far_imlp; post-hoc поверх far_imlp (условный логит, 5 признаков CF, половины пользователей) +0.00024 / +0.00034 нат/клик "
      "(P1: −0.00001). Сигнал слабый, но знак на обеих половинах «+»; прогноз внутри сети снижен до +0.0002…+0.0008, P(≥ +0.002) ~3%. `--cfv` в `nn_rank.py` "
      "(копия до правки — `D:" + BS + "avitoTech" + BS + "tmp" + BS + "nn_rank_backup_2211b.py`; без флага поведение прежнее): CPU-тест прошёл (`D:" + BS + "avitoTech" + BS
      + "tmp" + BS + "cpu_cfv`), в батчах окно 0 — нет векторов, окна 1 / 2 train — 44% кандидатов, 39–43% событий, val окно 2 — 34%. Задачи 092azaf far_cfv (s21), "
      "092azag far_cfv_s22 — после R-pre. Критерии — как в предрегистрации (02:05).")


def chron(s):
    return s.rstrip("\n") + CH + "\n"


def hyp(s):
    old = "подтверждение — дальний val и val2 ≥ +0.0008 |"
    assert s.count(old) == 1
    return s.replace(old, "подтверждение — дальний val и val2 ≥ +0.0008; до GPU: AUC CF 0.57 (без covis-связи 0.54), post-hoc +0.0003 нат/клик → прогноз "
                          "+0.0002…+0.0008; в очереди 092azaf far_cfv, 092azag far_cfv_s22 |")


OLD_CL = "- **`--main-w W` (22.11, H20 R-pre):**"
NEW_CL = ("- **`--cfv` (22.11, H11):** CF-векторы товаров (`28_cfvec.py` → `D:" + BS + "avitoTech" + BS + "feats" + BS + "cfv" + BS + "P{1,2}.npz`, SVD ранга 64 графа covis "
          "по корзинам; P3 для ближних не построен) — 9 признаков кандидата из cos CF с историей + пара (cos, есть) в парном MLP; до GPU слабо (AUC 0.57, post-hoc "
          "+0.0003 нат/клик); тест 092azaf far_cfv, 092azag far_cfv_s22 против far_imlp / _s22.\n" + OLD_CL)


def cl(s):
    assert s.count(OLD_CL) == 1
    return s.replace(OLD_CL, NEW_CL)


rw("CHRONICLE.md", chron)
rw(os.path.join("agents", "HYPOTHESES.md"), hyp)
rw("CLAUDE.md", cl)
