"""20.11 вечер: паблик eq_L8g (L8b − s54 + s65 GELU) −0.0008 к eq_L8b при val +0.0007 / K +0.0002. Разбор на паблике:
  eq_P0g — eq_P0 с заменой s54 -> s65 (окно до конца дня ленты, как 29.09): к eq_P0 0.38893
  eq_P1g — eq_P1 с заменой (окно до конца следующего дня, как 28.09): к eq_P1 0.39011
  eq_L9g — L8b + s65 без удаления s54 (полное окно): к eq_L8b 0.39166 и eq_L8g 0.39091 — вклад s65 отдельно от удаления s54"""
import shutil
import subprocess
import sys

C = r"D:\avitoTech\competition"
L8 = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_s64",
      "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62"]
G = "nn_cv_lead_gelu_s65"
L8g = [x for x in L8 if x != "nn_cv_lead_s54"] + [G]
JOBS = {
    "eq_P0g": [f"runs/{x}_tc0" for x in L8g],
    "eq_P1g": [f"runs/{x}_tc1" for x in L8g],
    "eq_L9g": [f"runs/{x}" for x in L8 + [G]],
}
for name, runs in JOBS.items():
    r = subprocess.run([sys.executable, "blend_eq.py", "--runs", ",".join(runs), "--data", "competition", "--out", f"runs/{name}"],
                       cwd=C, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(name, (r.stdout.strip().splitlines() or ["?"])[-1], r.stderr[-300:] if r.returncode else "", flush=True)
    if r.returncode == 0:
        shutil.copyfile(rf"{C}\runs\{name}\submission.parquet", rf"{C}\runs\{name}\submission_{name}.parquet")
