"""22.11: итог R-pre на 6 эпохах (H20) — CLAUDE.md, HYPOTHESES.md, CHRONICLE.md."""
import os

ROOT = r"D:\avitoTech\competition"


def upd(name, fn):
    p = os.path.join(ROOT, name)
    s = open(p, "rb").read().decode("utf-8")
    s2 = fn(s)
    assert s2 != s
    assert not [c for c in s2 if ord(c) < 32 and c not in "\n\r"]
    open(p + ".tmp", "wb").write(s2.encode("utf-8"))
    os.replace(p + ".tmp", p)
    print("ok", name)


RES = ("**6 эп. (22.11): Kt +0.00033 ± 0.00019 (1.8σ), val2 q>0.9 +0.0003 ± 0.0004, дальний val +0.0001 ± 0.0006 (одиночные val 0.38873 / 0.38905 "
       "против 0.38902 / 0.38851) — среднее ~+0.0002 < +0.0006: не подтверждено, выигрыш тает с эпохами (3 эп. Kt +0.0005) — ускорение; H20 закрыт.**")

OLD1 = "подтверждение — среднее ≥ +0.0006 при Kt ≥ +0.0003."


def claude(s):
    assert s.count(OLD1) == 1
    return s.replace(OLD1, OLD1 + " " + RES)


def hyp(s):
    lines = s.split("\n")
    idx = [i for i, l in enumerate(lines) if l.startswith("| H20 |")]
    assert len(idx) == 1
    l = lines[idx[0]].rstrip()
    assert l.endswith("|")
    lines[idx[0]] = l[:-1].rstrip() + " " + RES + " |"
    return "\n".join(lines)


CHR = """
**22.11 ~19:00: R-pre (H20) на 6 эпохах — не подтверждён, закрыт.** 095a far_rpre_e6 (val 0.38873), 095b far_rpre_e6_s22 (0.38905) против far_imlp_e6 (0.38902) / _s22 (0.38851); судьи — `D:\\avitoTech\\tmp\\wait_rpre_e6.log`. Бленд 2 сидов к бленду базы: Kt +0.00033 ± 0.00019 (1.8σ), K-far +0.00033 ± 0.00016, val2 все +0.0006 ± 0.0003, q>0.9 +0.0003 ± 0.0004 (д11 +0.0018, д12 −0.0002, д13 +0.0003), дальний val +0.0001 ± 0.0006 (д16 +0.0005, д18 −0.0003); одиночные: s21 val −0.0003, val2 q>0.9 +0.0005; s22 val +0.0005, val2 q>0.9 0.0000. Близость к ранкеру 0.0858 / 0.0864. Предрегистрация: подтверждение — среднее трёх судей ≥ +0.0006 при Kt ≥ +0.0003; получено ~+0.0002. На 3 эп. Kt +0.0005 (3σ), на 6 — +0.0003: выигрыш тает с эпохами — ускорение, не потолок. Очередь: 096_nn_cv_lead_all_s67 стартовала 18:31 (трансформер ReLU на 512 файлах), после неё очередь пуста.
"""


def chron(s):
    assert "22.11 ~19:00" not in s
    return s.rstrip("\n") + "\n" + CHR


upd("CLAUDE.md", claude)
upd("agents/HYPOTHESES.md", hyp)
upd("CHRONICLE.md", chron)
