"""Пересчёт предсказаний готовых сетей в fp32 на CPU (аудит Fable: bf16-cos под autocast стоит ~0.0003 на сеть).
Для каждой сети: копия model.pt в runs\\<имя>_f32\\, predict --device cpu --fp32-sim (val + test). Готовое пропускается."""
import os
import shutil
import subprocess
import sys
import time

R = r"D:\avitoTech\competition\runs"
NETS = sys.argv[1:] or ["nn_pair12_s36", "nn_cv_e12s4", "nn_cv_e12s3", "nn_pair12_s37", "far_tau3w1"]
env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
           TEMP=r"D:\avitoTech\tmp", TMP=r"D:\avitoTech\tmp")
for n in NETS:
    dst = os.path.join(R, n + "_f32")
    if os.path.exists(os.path.join(dst, "submission.parquet")):
        print(n, "готово", flush=True)
        continue
    os.makedirs(dst, exist_ok=True)
    for f in ("model.pt", "config.json"):
        if os.path.exists(os.path.join(R, n, f)) and not os.path.exists(os.path.join(dst, f)):
            shutil.copy(os.path.join(R, n, f), os.path.join(dst, f))
    t0 = time.time()
    print(f"{n}: predict на CPU в fp32 ...", flush=True)
    with open(os.path.join(r"D:\avitoTech\competition", f"runs_{n}_f32.log"), "a", encoding="utf-8") as lg:
        r = subprocess.run([sys.executable, "nn_rank.py", "predict", "--data", r"D:\avitoTech\competition\competition", "--out", dst,
                            "--device", "cpu", "--fp32-sim", "--heartbeat", "120"],
                           cwd=r"D:\avitoTech\competition", env=env, stdout=lg, stderr=subprocess.STDOUT,
                           creationflags=0x00004000)
    print(f"{n}: код {r.returncode}, {time.time() - t0:.0f} с", flush=True)
