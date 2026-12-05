"""20.11 ночь: решающая проверка H15 на 6 эпохах (3 эп. вознаграждают ускорение, а не потолок): far_ret_e6 s21 / s22 против
far_imlp_e6 (0.38902) / far_imlp_e6_s22 (0.38851). Создавать только если второй сид 3 эп. (092aa) не опроверг H15.
Шаблон — 092a_far_ret.bat; --epochs 6, --eval-every 6000 как у far_imlp_e6 (проверить по config)."""
import json
import os

T = r"D:\avitoTech\competition\tasks"
cfg = json.load(open(r"D:\avitoTech\competition\runs\far_imlp_e6\config.json"))
print("far_imlp_e6 config:", {k: cfg.get(k) for k in ["arch", "item_mlp", "aux_pos", "day_max", "ist_eval_window", "fp32_sim"]})
src = open(os.path.join(T, "092a_far_ret.bat"), "rb").read().decode("ascii")
assert src.count("--epochs 3") == 1 and src.count("--seed 21") == 1


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace("\r\n", "")
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


for task, run, seed in [("092ab_far_ret_e6", "far_ret_e6", 21), ("092ac_far_ret_e6_s22", "far_ret_e6_s22", 22)]:
    lines = src.split("\r\n")
    lines[1] = (f"REM 20.11 H15 decisive test: retriever teacher (--aux-ret 0.5 --ret-feat), far pair + tower, 6 ep, seed {seed} (~2.3 h); "
                f"base far_imlp_e6 (s21 0.38902) / far_imlp_e6_s22 (0.38851); judge K-far (cfd_probe.py), far val, val2 q>0.9")
    body = "\r\n".join(lines[2:])
    body = body.replace("092a_far_ret", task).replace(r"runs\far_ret", "runs\\" + run).replace("runs_far_ret.log", f"runs_{run}.log")
    body = body.replace("--epochs 3", "--epochs 6").replace("--seed 21", f"--seed {seed}")
    assert body.count(run) >= 8 and "092a_far_ret." not in body, body
    write(os.path.join(T, task + ".bat"), "\r\n".join(lines[:2]) + "\r\n" + body)
