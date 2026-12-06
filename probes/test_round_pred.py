"""06.12: ученики eq_kd7 на test при окне канала, округлённом вверх (A:QWUP), GPU fp32. Режимы: t0 (как раньше, вниз — тот же путь инференса),
tup48, tup96. Выход runs\<сеть>_<режим>\submission.parquet (+ val_pred из <сеть>_<val-режим> для blend_eq).
Старое описание: ученики eq_kd7 на test без канала.
Выход: runs\\<сеть>_toff\\submission.parquet (+ val_pred из <сеть>_voff для blend_eq). Диагностика смеси «половина A без канала»."""
import argparse
import ctypes
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:  # noqa: BLE001
    pass
R = Path(r"D:\avitoTech\competition\runs")
DATA = n.find_root(Path(r"D:\avitoTech\competition\competition"))
NETS = ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_all_e10_s95", "nn_hz_lead_kd_e10_s96",
        "nn_hz_lead_kd_all_e10_s97", "nn_hz_lead_kd_b4_e10_s98", "nn_hz_lead_kd_all_e10_s99"]
E = {}
MODES = {"t0": (0.0, "day"), "tup48": (48.0, "up48"), "tup96": (96.0, "v96up96")}
for mode in sys.argv[1].split(","):
    n.LEAD_ROUND_UP, vsrc = MODES[mode]
    for net in NETS:
        dst = R / f"{net}_{mode}"
        if (dst / "submission.parquet").exists():
            n.log(f"{dst.name}: готово"); continue
        cfg, sd, info = n.load_ckpt(R / net, "best")
        cfg["fp32_sim"] = True
        n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
        model = n.build_model(cfg).to(torch.device("cuda"))
        model.load_state_dict(sd)
        n.need_pop(cfg, DATA, ["test"])
        if "test" not in E:
            E["test"] = n.load_embeddings(DATA, "test", True)
        args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
        n.log(f"{net}: test [{mode}] ({info})")
        p = n.predict_split(model, n.parts(DATA, "test"), E["test"], args, torch.device("cuda"))
        dst.mkdir(exist_ok=True)
        n.write_test(DATA, p, dst / "submission.parquet")
        shutil.copy(R / f"{net}_{vsrc}" / "val_pred.parquet", dst / "val_pred.parquet")
        del model
        torch.cuda.empty_cache()
n.log("готово")
