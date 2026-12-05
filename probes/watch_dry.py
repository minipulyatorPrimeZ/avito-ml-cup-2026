src = open(r"D:\avitoTech\competition\vast\vast_watch.py", encoding="utf-8").read().split("left = dict(MACHINES)")[0]
exec(src)
for m, (iid, jf) in MACHINES.items():
    names = jobs(jf)
    rc, out = sh("source /d/avitoTech/competition/vast/home_conn.sh; timeout 60 $SSH 'cd /workspace/code/runs && ls' 2>/dev/null", m, 120)
    print(m, iid, names, "| on box:", out.split())
