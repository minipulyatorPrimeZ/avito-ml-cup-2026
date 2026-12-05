"""17.11: пересуд закрытых дальних тестов на val3 (ленты ранкера дней 11–13, 175 тыс.; судья j_far.py Fable J). Печатает K-far и M по каждой паре + по дням.
Пары — из отчёта J (раздел 4) и контроли (башня, эпохи, сиды)."""
import re
import subprocess
import sys

PAIRS = [
    ("контроль: башня 3 сида − база 3 сида", "far_imlp,far_imlp_s22,far_imlp_s23", "far_f32,far_f32_s22,far_f32_s23"),
    ("контроль: сид s21 − s22 (база)", "far_f32", "far_f32_s22"),
    ("контроль: 6 эп. − 3 эп. (база, 2 сида)", "far_f32_e6,far_f32_e6_s22", "far_f32,far_f32_s22"),
    ("башня на 6 эп. − база 6 эп.", "far_imlp_e6,far_imlp_e6_s22", "far_f32_e6,far_f32_e6_s22"),
    ("dropout 0.05, трансформер (cv)", "far_cv_do05", "far_e3_cv"),
    ("dropout 0.05, трансформер (hn)", "far_hn_do05", "far_hn_e3"),
    ("dropout 0.05, pair", "far_pdo05", "far_ptc12"),
    ("GELU", "far_gelu_e3", "far_e3_cv"),
    ("lr 6e-4", "far_cv_lr06", "far_e3_cv"),
    ("2 слоя истории", "far_cv_hl2", "far_e3_cv"),
    ("PL-голова k5", "far_pl5", "far_tau3w1"),
    ("PL-голова k10", "far_pl10", "far_tau3w1"),
    ("вес головы 2", "far_tau3w2", "far_tau3w1"),
    ("tau 1 − tau 3", "far_tau1", "far_tau3"),
    ("loss excl", "far_hn_excl", "far_hn_e3"),
    ("--exposed", "far_hn_exp", "far_hn_e3"),
    ("feed-eq", "far_feq", "far_tau3w1"),
    ("вес случайных лент ×3", "far_rw3", "far_tau3w1"),
    ("вес случайных лент ×10", "far_rw10", "far_tau3w1"),
    ("вес случайных лент ×30", "far_rw30", "far_tau3w1"),
    ("pair 16+8 − 8+4 (3 эп.)", "far_ptc24", "far_ptc12"),
    ("pair 16+8 − 8+4 (6 эп.)", "far_ptc24_e6", "far_ptc12_e6"),
    ("pair ширина ×2 (pair-w 2)", "far_pw12", "far_ptc12"),
    ("pair-jit", "far_pjit12", "far_ptc12"),
    ("pair-sel (отбор)", "far_psl12", "far_ptc12"),
    ("башня ширина 4d (2 сида) − башня (3)", "far_imlp_h4,far_imlp_h4_s22", "far_imlp,far_imlp_s22,far_imlp_s23"),
    ("башня FiLM (2) − башня (3)", "far_ifilm,far_ifilm_s22", "far_imlp,far_imlp_s22,far_imlp_s23"),
    ("d256 pair 6 эп. − башня 6 эп. (2)", "far_d256_e6", "far_imlp_e6,far_imlp_e6_s22"),
    ("d192 трансформер 6 эп.", "far_hn_d192_e6", "far_cv_e6"),
    ("дистилляция (2) − база (3)", "far_kd,far_kd_s22", "far_f32,far_f32_s22,far_f32_s23"),
    ("псевдо-ленты aux-hist − база (3)", "far_hist", "far_f32,far_f32_s22,far_f32_s23"),
]
for name, a, b in PAIRS:
    r = subprocess.run([sys.executable, r"D:\avitoTech\tmp\fable\j_far.py", a, b], capture_output=True, text=True, encoding="utf-8",
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    out = r.stdout
    k = re.search(r"K-far.*?A − B = ([+-][\d.]+) ± ([\d.]+)", out)
    m = re.search(r"\nM .*?A − B = ([+-][\d.]+) ± ([\d.]+)", out)
    days = re.findall(r"день (\d+): A − B = ([+-][\d.]+)", out)
    if not k:
        print(f"{name:42s} ОШИБКА: {(r.stderr or out)[-300:]}", flush=True)
        continue
    print(f"{name:42s} K {float(k.group(1)):+.4f} ± {float(k.group(2)):.4f} ({float(k.group(1)) / float(k.group(2)):+.1f}σ) | "
          + " ".join(f"д{d} {float(v):+.4f}" for d, v in days) + (f" | M {float(m.group(1)):+.4f}" if m else ""), flush=True)
