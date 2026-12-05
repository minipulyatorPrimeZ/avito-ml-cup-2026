"""02.12 night watcher (runs at home in its own window): every 10 min, for each rented machine — when all its jobs have runs/<name>/DONE,
copy the runs home (vast/fetch.sh: without last*.pt, never overwrites), check each fetched run has model.pt, val_pred.parquet and
submission.parquet, then DESTROY the instance (stops billing). Log: D:\\avitoTech\\tmp\\vast_watch.log. Stops when no machines are left."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\avitoTech\competition")
LOG = Path(r"D:\avitoTech\tmp\vast_watch.log")
BASH = r"C:\Program Files\Git\bin\bash.exe"
VAST = r"D:\avitoTech\pylib\vastai\bin\vastai.exe"
MACHINES = {"A": ("63734768", "jobs_A.txt"), "C": ("63743587", "jobs_C.txt")}
ENV = dict(os.environ, PYTHONPATH=r"D:\avitoTech\pylib\vastai", PYTHONIOENCODING="utf-8")


def log(s):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("[%d.%m %H:%M:%S] ") + s + "\n")


def jobs(fn):
    out = []
    for line in (ROOT / "vast" / fn).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def sh(cmd, machine, timeout=3600):
    env = dict(ENV, VAST_HOST_FILE=f"/d/avitoTech/competition/vast/host_{machine}.txt")
    r = subprocess.run([BASH, "-c", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


left = dict(MACHINES)
log("watcher started: " + ", ".join(f"{m}={v[0]}" for m, v in left.items()))
while left:
    for m, (iid, jf) in list(left.items()):
        names = jobs(jf)
        try:
            rc, out = sh("source /d/avitoTech/competition/vast/home_conn.sh; timeout 60 $SSH 'cd /workspace/code/runs && for n in "
                         + " ".join(names) + "; do [ -f $n/DONE ] && echo DONE:$n; done' 2>/dev/null", m, 120)
        except Exception as e:  # noqa: BLE001
            log(f"{m}: check failed {e}")
            continue
        done = [n for n in names if f"DONE:{n}" in out]
        if len(done) < len(names):
            continue
        log(f"{m}: all {len(names)} jobs done, fetching")
        rc, out = sh("bash /d/avitoTech/competition/vast/fetch.sh " + " ".join(names), m, 7200)
        log(f"{m}: fetch rc={rc}: " + " | ".join(out.strip().splitlines()[-len(names) - 2:]))
        ok = all(all((ROOT / "runs" / n / f).exists() for f in ("model.pt", "val_pred.parquet", "submission.parquet")) for n in names)
        if not ok:
            log(f"{m}: fetched files incomplete — NOT destroying, will retry")
            continue
        r = subprocess.run(f'echo y | "{VAST}" destroy instance {iid}', shell=True, capture_output=True, text=True, env=ENV)
        log(f"{m}: destroy {iid}: {(r.stdout + r.stderr).strip()[-200:]}")
        del left[m]
    if left:
        time.sleep(600)
log("watcher finished")
