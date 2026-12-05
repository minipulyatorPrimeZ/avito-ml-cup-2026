"""24.11: итоги H24 (Muon) и H25 (KD) + новый рецепт членов: канал f5 + Muon lr 1e-3 + WSD + distill T4. Записи в CHRONICLE / CLAUDE / HYPOTHESES."""
import os

ROOT = r"D:\avitoTech\competition"
T = os.path.join(ROOT, "tasks")
CRLF = "\r\n"
TEACH = r"D:\avitoTech\feats\teach_T4"
BASE = (r"--aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --exclude-dir %FEATS%\train "
        r"--lead --lead-dir D:\avitoTech\feats\lead_rnd --opt muon --sched wsd --lr 1e-3 --wd 0.02 --distill 1.0 --distill-dir " + TEACH)
for pre, run, extra in (("099a", "nn_pair12_lead_mkd_e12_s79", "--epochs 12 --seed 79 --arch pair --pair-cv --pair-topk 8 --pair-last 4"),
                        ("099b", "nn_cv_lead_mkd_s80", "--epochs 12 --seed 80")):
    L = ["@echo off", "REM 24.11 new member recipe: channel + Muon lr 1e-3 + WSD + distill T4",
         rf"if not exist runs\{run}\submission.parquet (",
         f'  %PY% nn_rank.py train --data "%DATA%" --out runs\\{run} {extra} {BASE} >> runs_{run}.log 2>&1',
         ")", rf"if exist runs\{run}\submission.parquet echo done > tasks\{pre}_{run}.done", ""]
    body = CRLF.join(L)
    assert all(ord(c) < 128 for c in body)
    p = os.path.join(T, f"{pre}_{run}.bat")
    assert not os.path.exists(p)
    open(p + ".tmp", "wb").write(body.encode("ascii")); os.replace(p + ".tmp", p)
    print(os.path.basename(p))
os.replace(os.path.join(T, "098ad_far_d384_e6_resume.bat"), os.path.join(T, "098ad_far_d384_e6_resume.bat.hold"))


def upd(name, fn):
    p = os.path.join(ROOT, name)
    s = open(p, "rb").read().decode("utf-8")
    s2 = fn(s)
    assert s2 != s and not [c for c in s2 if ord(c) < 32 and c not in "\n\r"]
    open(p + ".tmp", "wb").write(s2.encode("utf-8")); os.replace(p + ".tmp", p)
    print("ok", name)


RES = ("**24.11 17:00: H24 Muon и H25 дистилляция — оба подтверждены.** Muon (дальние 6 эп., s21, к far_imlp_e6): **lr 1e-3 — Kt +0.00176 ± 0.00028 (6.3σ), K +0.00136, val2 все +0.0013 ± 0.0004 "
       "(д11 +0.0018, д12 +0.0011, д13 +0.0011), val +0.0007 ± 0.0009 (far_muon_lr1_e6 0.38973)**; lr 2e-3 — Kt +0.0005, val −0.0010 (0.38800). Дистилляция T4 (учитель 1461 с на всём train): "
       "ученик pair s76 (0.39295) к s45 / s47 — K +0.00070 (3.8σ) / +0.00048 (2.7σ), R +0.0014 / +0.0013, val +0.0001 / +0.0014; трансформер s77 (0.39299) к s46 / s48 — K +0.00064 (3.1σ) / +0.00112 (5.4σ), "
       "R +0.0018 / +0.0012, val +0.0009 / +0.0007; pair с каналом s78 0.39422 (судьи R — в сводке 098zz). Новый рецепт членов: канал + Muon lr 1e-3 + WSD + distill T4 — 099a nn_pair12_lead_mkd_e12_s79, "
       "099b nn_cv_lead_mkd_s80 (после HL-1 и сводки судей); продолжение d384 — .hold.")


def chron(s):
    assert "24.11 17:00: H24" not in s
    return s.rstrip("\n") + "\n\n" + RES + "\n"


def claude(s):
    a = "Тест: 098aaa (lr 2e-3), 098aab (lr 1e-3) против far_imlp_e6."
    assert s.count(a) == 1
    s = s.replace(a, a + " **Итог 24.11: lr 1e-3 — Kt +0.0018 (6σ), val2 +0.0013, val +0.0007; lr 2e-3 — хуже. Берём lr 1e-3.**")
    b = "ученик 098aad nn_pair12_imlp_kd_s76 (`--distill 1.0`) против s45 / s47."
    assert s.count(b) == 1
    return s.replace(b, b + " **Итог 24.11: pair K +0.0006, R +0.0013, val +0.0008; трансформер K +0.0009, R +0.0015, val +0.0008 — берём. Новый рецепт членов: канал + Muon lr 1e-3 + WSD + distill T4 (099a, 099b).**")


upd("CHRONICLE.md", chron)
upd("CLAUDE.md", claude)
