"""OOF-прогнозы ближних сетей с каналом будущего на 32 исключённых файлах train, два варианта (одна загрузка эмбеддингов train):
  <имя>_w48 — канал включён, окно при оценке не больше обученного (правка Fable G: min(доступное, 96 − 1e-3), т.е. до 48 ч);
  <имя>_off — канал выключен (nn_rank.LEAD_OFF: окно 0, признаки канала нулевые).
Для разложения эффекта канала (Fable I): (вкл − выкл) на R (случайные ленты) + (выкл − база) на K (ленты ранкера, i_judge.py).
Копия model.pt/config.json в новые папки, OOF -> <папка>\\oof_train. CPU (видеокарта занята), эмбеддинги train в RAM — один такой процесс.
  python run_oof_leadoff.py nn_pair12_lead_s49 [nn_cv_lead_s50 ...]"""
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
torch.set_num_threads(6)
R = Path(r"D:\avitoTech\competition\runs")
DATA = n.find_root(Path(r"D:\avitoTech\competition\competition"))
E_tr = None
for run in sys.argv[1:]:
    for suffix, off in (("_nofut", "nofut"),):
        src, dst = R / run, R / (run + suffix)
        dst.mkdir(exist_ok=True)
        for f in ("model.pt", "config.json"):
            if not (dst / f).exists():
                shutil.copy(src / f, dst / f)
        cfg, _, info = n.load_ckpt(dst, "best")
        assert cfg.get("lead"), f"{run}: сеть без --lead"
        n.need_pop(cfg, DATA, ["train"])
        n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
        n.LEAD_OFF = False
        n.LEAD_NOFUT = (off == "nofut")
        if E_tr is None:
            E_tr = n.load_embeddings(DATA, "train", True)
        args = argparse.Namespace(out=dst, ckpt="best", exclude_dir=Path(r"D:\avitoTech\feats\train"), hmax=cfg["hmax"],
                                  eval_tokens=24000, max_bs=256, amp=False)
        n.log(f"{run}{suffix}: OOF, канал {'выключен' if off else 'включён (окно ≤ 48 ч)'} ({info}) -> {dst / 'oof_train'}")
        n.predict_oof_train(args, DATA, torch.device("cpu"), E_tr)
print("готово", flush=True)
