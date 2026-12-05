"""04.12: catalog of all nn_rank.py training runs with the exact command (from tasks/*.bat*, run_*.bat, vast/jobs*.txt)
and the best val NDCG from runs/<name>/history.json. Output: JSON (for the hypothesis history) + markdown table."""
import glob
import json
import os
import re

C = r"D:\avitoTech\competition"
srcs = sorted(glob.glob(os.path.join(C, "tasks", "*.bat*"))) + sorted(glob.glob(os.path.join(C, "*.bat"))) \
    + sorted(glob.glob(os.path.join(C, "vast", "*.txt"))) + sorted(glob.glob(os.path.join(C, "vast", "*.sh")))
cmds = {}
for p in srcs:
    try:
        txt = open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    for line in txt.splitlines():
        if "nn_rank.py" not in line or " train" not in line:
            continue
        m = re.search(r"--out\s+\"?([^\s\"]+)", line)
        if not m:
            continue
        name = re.split(r"[\\/]", m.group(1).rstrip("\\/"))[-1]
        if name.startswith("%") or "$" in name:
            continue
        s = line.strip()
        s = re.sub(r"^.*?nn_rank\.py", "python nn_rank.py", s)
        s = re.sub(r"\s*>>?\s*\S+\.log.*$", "", s)
        s = re.sub(r"\s*2>&1.*$", "", s)
        s = s.replace('"%DATA%"', "$DATA").replace("%DATA%", "$DATA").replace("%FEATS%", "$FEATS")
        s = re.sub(r"D:\\avitoTech\\feats", "$FEATS", s)
        s = re.sub(r"/workspace/feats", "$FEATS", s)
        s = re.sub(r"--data\s+\S+", "--data $DATA", s)
        cmds.setdefault(name, (os.path.relpath(p, C), s))


def best(name):
    h = os.path.join(C, "runs", name, "history.json")
    if not os.path.exists(h):
        return None
    try:
        H = json.load(open(h))
        v = [x.get("val_ndcg") for x in H if x.get("val_ndcg") is not None]
        return round(max(v), 5) if v else None
    except Exception:
        return None


out = {k: {"src": v[0], "cmd": v[1], "val": best(k)} for k, v in cmds.items()}
json.dump(out, open(r"D:\avitoTech\tmp\run_catalog.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "runs with commands;", sum(1 for v in out.values() if v["val"] is not None), "with val")
