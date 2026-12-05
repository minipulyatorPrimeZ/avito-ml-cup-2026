"""20.11: учитель-отборщик (--aux-ret 0.5 --ret-feat) на дальней базе far_imlp (3 эп.), сиды 21 и 22 — сразу после 092.
Шаблон 088h_far_imlp_cfd.bat (та же база + val2 + val3). Сравнение парно по сидам: far_ret − far_imlp (s21), far_ret_s22 − far_imlp_s22."""
import os

T = r"D:\avitoTech\competition\tasks"
src = open(os.path.join(T, "088h_far_imlp_cfd.bat"), "rb").read().decode("ascii")
assert src.count("--cf-drop 0.3") == 1 and src.count("--seed 21") == 1


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"]
    assert all(ord(c) < 128 for c in s)
    assert "\n" not in s.replace("\r\n", "")
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


for task, run, seed in [("092a_far_ret", "far_ret", 21), ("092aa_far_ret_s22", "far_ret_s22", 22)]:
    lines = src.split("\r\n")
    lines[1] = (f"REM 20.11 retriever teacher (--aux-ret 0.5 --ret-feat: InfoNCE 'item was in this user feed' vs same-category items "
                f"of other feeds + cos feature), far pair + tower, seed {seed}, 3 ep (~1.2 h); base far_imlp same seed; judge far val, val2 q>0.9, val3")
    body = "\r\n".join(lines[2:])
    body = body.replace("088h_far_imlp_cfd", task).replace("far_imlp_cfd", run)
    body = body.replace("--cf-drop 0.3", "--aux-ret 0.5 --ret-feat").replace("--seed 21", f"--seed {seed}")
    assert "cfd" not in body and "088h" not in body and body.count(run) >= 8, body
    write(os.path.join(T, task + ".bat"), "\r\n".join(lines[:2]) + "\r\n" + body)
