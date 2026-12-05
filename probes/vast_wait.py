import json, os, subprocess, sys, time
env = dict(os.environ, PYTHONPATH=r"D:\avitoTech\pylib\vastai", PYTHONIOENCODING="utf-8")
V = r"D:\avitoTech\pylib\vastai\bin\vastai.exe"
t0 = time.time()
while time.time() - t0 < float(sys.argv[2] if len(sys.argv) > 2 else 600):
    r = subprocess.run([V, "show", "instance", sys.argv[1], "--raw"], capture_output=True, text=True, encoding="utf-8", env=env)
    try:
        d = json.loads(r.stdout)
    except Exception:
        print("не разобрал ответ:", r.stdout[:200], r.stderr[:200]); time.sleep(15); continue
    st = d.get("actual_status"); msg = (d.get("status_msg") or "")[:120]
    ports = d.get("ports") or {}
    p22 = ports.get("22/tcp")
    print(f"[{time.time()-t0:4.0f}s] статус {st}; {msg}", flush=True)
    if st == "running":
        print("ssh proxy:", d.get("ssh_host"), d.get("ssh_port"))
        print("direct:", d.get("public_ipaddr"), p22[0]["HostPort"] if p22 else None)
        print("gpu:", d.get("num_gpus"), d.get("gpu_name"), "ram GB:", round((d.get("cpu_ram") or 0) / 1024), "disk:", d.get("disk_space"), "$/h:", d.get("dph_total"))
        break
    time.sleep(15)
