"""Пересчёт far_lead-сетей на val с полным окном будущего (--lead-val full: 96 ч, поток val ∪ test) на CPU: копия model.pt в runs\<имя>_vfull\.
Готовое пропускается."""
import os
import shutil
import subprocess
import sys
import time

R = r"D:\avitoTech\competition\runs"
NETS = sys.argv[1:] or ["far_lead", "far_lead_s22"]
env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
           TEMP=r"D:\avitoTech\tmp", TMP=r"D:\avitoTech\tmp")
for n in NETS:
    dst = os.path.join(R, n + "_vfull")
    if os.path.exists(os.path.join(dst, "submission.parquet")):
        print(n, "готово", flush=True)
        continue
    os.makedirs(dst, exist_ok=True)
    for f in ("model.pt", "config.json"):
        if os.path.exists(os.path.join(R, n, f)) and not os.path.exists(os.path.join(dst, f)):
            shutil.copy(os.path.join(R, n, f), os.path.join(dst, f))
    t0 = time.time()
    print(f"{n}: predict на CPU в fp32 ...", flush=True)
    with open(os.path.join(r"D:\avitoTech\competition", f"runs_{n}_vfull.log"), "a", encoding="utf-8") as lg:
        r = subprocess.run([sys.executable, "nn_rank.py", "predict", "--data", r"D:\avitoTech\competition\competition", "--out", dst,
                            "--device", "cpu", "--fp32-sim", "--lead-val", "full", "--heartbeat", "120"],
                           cwd=r"D:\avitoTech\competition", env=env, stdout=lg, stderr=subprocess.STDOUT,
                           creationflags=0x00004000)
    print(f"{n}: код {r.returncode}, {time.time() - t0:.0f} с", flush=True)
