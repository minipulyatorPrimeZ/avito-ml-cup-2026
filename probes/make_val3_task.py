"""17.11 (отчёт Fable J, п. 0): пересуд закрытых дальних тестов на val3 (ленты ранкера дней 11–13, 175 тыс.; судья j_far.py) — прогноз готовых
дальних сетей без обучения: eval_val2.py runs\\<имя> --v2 D:\\avitoTech\\val3 --tag v3 -> runs\\<имя>\\val2_pred_v3.parquet.
Ставится после 088b и до 088e (dir /on: 088d_ < 088dz < 088e_). CRLF, ASCII, пути — raw-строки. Сети с --lead не включены (нужен val3\\lead_rnd)."""
import os

T = r"D:\avitoTech\competition\tasks"
NETS = ("far_cv_do05 far_e3_cv far_hn_do05 far_hn_e3 far_pdo05 far_ptc12 far_gelu_e3 far_cv_lr06 far_cv_hl2 far_pl5 far_pl10 far_tau3w2 "
        "far_tau3w1 far_tau1 far_tau3 far_hn_excl far_hn_exp far_feq far_rw3 far_rw10 far_rw30 far_ptc24 far_ptc24_e6 far_ptc12_e6 far_pw12 "
        "far_pjit12 far_psl12 far_imlp_h4 far_imlp_h4_s22 far_ifilm far_ifilm_s22 far_imlp far_imlp_s22 far_imlp_s23 far_d256_e6 far_imlp_e6 "
        "far_imlp_e6_s22 far_hn_d192_e6 far_cv_e6 far_kd far_kd_s22 far_f32 far_f32_s22 far_f32_s23 far_f32_e6 far_f32_e6_s22 far_hist").split()
nm = "088dz_val3_rejudge"
lines = ["@echo off", f"REM 17.11 Fable J #0: predict {len(NETS)} closed far nets on val3 (ranker feeds days 11-13) for judge j_far.py; no training",
         r"if not exist D:\avitoTech\val3\DONE (echo val3 not ready >> runs_val3_rejudge.log & goto :eof)"]
for n in NETS:
    lines.append(f"if not exist runs\\{n}\\val2_pred_v3.parquet %PY% eval_val2.py runs\\{n} --v2 D:\\avitoTech\\val3 --tag v3 >> runs_val3_rejudge.log 2>&1")
lines.append(f"echo done > tasks\\{nm}.done")
txt = "\r\n".join(lines) + "\r\n"
assert all(ord(ch) >= 32 or ch in "\r\n" for ch in txt), "управляющий символ в задаче"
p = os.path.join(T, nm + ".bat")
assert not os.path.exists(p), p
with open(p, "wb") as fh:
    fh.write(txt.encode("ascii"))
print("записано", p, len(NETS), "сетей")
