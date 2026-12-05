import ctypes
import os
import runpy
import sys

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
F = r"D:\avitoTech\feats"
name, extra = sys.argv[1], sys.argv[2:]
folders = [F, os.path.join(F, "extra1"), os.path.join(F, "distill"), os.path.join(F, "covis"), os.path.join(F, "istlag")]
if "cprior" in extra:
    folders.append(os.path.join(F, "cprior"))
# статистики extra1, включавшие дни после строки (товар, пользователь, пользователь x категория), заменены на istlag
drop = ["pop_hist", "pop_cand", "pop_cand_rk", "item_n", "item_y", "item_dctr", "item_dctr_rk", "user_n", "user_y", "user_dctr", "user_feeds",
        "ucat_n", "ucat_y", "ucat_dctr", "ucat_dctr_rk"]
args = ["03_train.py", "train", "--feats", ",".join(folders), "--data", r"D:\avitoTech\competition\competition",
        "--out", os.path.join("runs", name), "--no-pos", "--lr", "0.02", "--leaves", "31", "--min-leaf", "500", "--ff", "0.5", "--early", "200",
        "--threads", "4", "--drop", ",".join(drop)]
os.chdir(r"D:\avitoTech\competition")
sys.path.insert(0, r"D:\avitoTech\competition")
sys.argv = args
runpy.run_path("03_train.py", run_name="__main__")
