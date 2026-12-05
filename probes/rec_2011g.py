"""20.11 23:55: итог H15 на 3 эп. -> HYPOTHESES (H15), CLAUDE.md."""
import os

C = r"D:\avitoTech\competition"


def rw(name, fn):
    p = os.path.join(C, name)
    raw = open(p, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    s = fn(raw.replace("\r\n", "\n"))
    assert not [c for c in s if ord(c) < 32 and c != "\n"]
    if crlf:
        s = s.replace("\n", "\r\n")
    with open(p + ".tmp", "wb") as fh:
        fh.write(s.encode("utf-8"))
    os.replace(p + ".tmp", p)
    print("ok", name)


def hyp(s):
    lines = s.split("\n")
    k = [i for i, l in enumerate(lines) if l.startswith("| H15 |")]
    assert len(k) == 1
    cells = lines[k[0]].split(" | ")
    cells[-1] = ("3 эп., 2 сида (20.11): far_ret 0.38730, _s22 0.38709 (база 0.38593 / 0.38671 / 0.38662); бленд к s21+s22 — K-far +0.00055 ± 0.00016, "
                 "val3 +0.0007, val2 q>0.9 +0.0004, дальний val +0.0008; к s22+s23 — K-far +0.00028, val3 +0.0006, val2 +0.0005, дальний +0.0013; "
                 "холодный позитив +0.0015…+0.0029 во всех судьях. Между порогами — решающая проверка 6 эп. (092ab, 092ac) идёт |")
    lines[k[0]] = " | ".join(cells)
    return "\n".join(lines)


OLD = "Тест: 092a far_ret / 092aa far_ret_s22 против far_imlp s21 / s22."
NEW = ("Тест 3 эп. (2 сида): к среднему базы K-far +0.0003…+0.0006, val3 +0.0007, дальний val +0.0008…+0.0013, val2 q>0.9 +0.0004; "
       "выигрыш на холодных позитивах (+0.0015…+0.0029) — эффект есть, скромный. Решающая — 6 эп.: 092ab far_ret_e6, 092ac far_ret_e6_s22 "
       "против far_imlp_e6 (0.38902) / _s22 (0.38851).")


def cl(s):
    assert s.count(OLD) == 1
    return s.replace(OLD, NEW)


rw(os.path.join("agents", "HYPOTHESES.md"), hyp)
rw("CLAUDE.md", cl)
