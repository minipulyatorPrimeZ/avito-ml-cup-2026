"""19.11: бленды-эмуляции привата на паблике (сети с каналом пересчитаны на test с обрезанным окном будущего, run_test_cap_pred.py).
  eq_P0   — 8 сетей L8b, окно до конца дня ленты (как 29.09);   eq_P0t2 — то же + трансформеры без канала s46, s48 (гейт H08)
  eq_P1   — 8 сетей L8b, окно до конца следующего дня (как 28.09); eq_P1t2 — то же + s46, s48
Паблик этих блендов = качество состава в положении дней привата на распределении test."""
import subprocess
import sys

L8 = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_s64",
      "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
T2 = ["runs/nn_cv_imlp_s46", "runs/nn_cv_imlp_s48"]
for cap in (0, 1):
    base = [f"runs/{x}_tc{cap}" for x in L8]
    for name, runs in ((f"eq_P{cap}", base), (f"eq_P{cap}t2", base + T2)):
        r = subprocess.run([sys.executable, "blend_eq.py", "--runs", ",".join(runs), "--data", "competition", "--out", f"runs/{name}"],
                           cwd=r"D:\avitoTech\competition", capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(name, (r.stdout.strip().splitlines() or ["?"])[-1], r.stderr[-300:] if r.returncode else "", flush=True)
