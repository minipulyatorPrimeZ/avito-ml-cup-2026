"""05.12: тест --hist-noemb. (1) Регрессия: модель s94 через новый nn_rank (флаг выключен) и через рабочий nn_rank дают одинаковые скоры
на батче val. (2) С флагом: в батче есть h_all, событий в нём больше, чем в h_mask (доля событий без эмбеддинга); модель hz с флагом
считает конечные скоры; доля «лишних» событий ~ 14%."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

DATA_P = Path(r"D:\avitoTech\competition\competition")
RUN = Path(r"D:\avitoTech\competition\runs\nn_hz_lead_kd_e10_s94")


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


def scores(n, flag):
    cfg, sd, info = n.load_ckpt(RUN, "best")
    cfg["fp32_sim"] = True
    if flag:
        cfg["hist_noemb"] = True
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    n.need_pop(cfg, n.find_root(DATA_P), ["val"])
    E = n.load_embeddings(n.find_root(DATA_P), "val", True)
    f = n.parts(n.find_root(DATA_P), "val")[0]
    blk = n.Block(f, E, cfg["hmax"], "val")
    b = blk.make(np.arange(128))
    model = n.build_model(cfg).eval()
    missing = model.load_state_dict(sd, strict=False)
    tb = n.to_dev(b, torch.device("cpu"))
    with torch.inference_mode():
        rel, _ = model(tb, both=True)
    return b, rel, missing


old = load_mod(r"D:\avitoTech\competition\nn_rank.py", "nn_old")
b0, r0, _ = scores(old, False)
new = load_mod(r"D:\avitoTech\repo_new\nn_rank.py", "nn_new")
b1, r1, m1 = scores(new, False)
cm = torch.from_numpy(b0["c_mask"])
print("регрессия (флаг выключен): max |Δ| =", float((r0 - r1)[cm].abs().max()), "| лишних ключей в батче:", set(b1) - set(b0))
b2, r2, m2 = scores(new, True)
print("с флагом: h_all есть:", "h_all" in b2, "| событий h_mask", int(b2["h_mask"].sum()), "h_all", int(b2["h_all"].sum()),
      f"(без эмбеддинга {1 - b2['h_mask'].sum() / b2['h_all'].sum():.3f})")
print("недостающие веса при загрузке s94 в модель с флагом:", m2.missing_keys, "| скоры конечны:", bool(torch.isfinite(r2[cm]).all()),
      "| отличие от без флага (ожидаемо ≠ 0):", float((r2 - r1)[cm].abs().max()))
