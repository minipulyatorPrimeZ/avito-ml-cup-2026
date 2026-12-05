"""Совместимость nn_rank.py после --item-film: старые чекпойнты (far_f32, far_imlp, nn_cv_e12s4) грузятся строго,
скоры на 2 файлах val совпадают с сохранёнными val_pred (GPU/bf16 против CPU/fp32 — корреляция ~1)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
R = Path(r"D:\avitoTech\competition\runs")
E = n.load_embeddings(D, "val", True)
files = parts(D, "val")[:2]
for run in ("far_f32", "far_imlp", "nn_cv_e12s4"):
    cfg, sd, info = n.load_ckpt(R / run, "best")
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    n.need_pop(cfg, D, ["val"])
    m = n.build_model(cfg)
    m.load_state_dict(sd, strict=True)
    a = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
    p = n.predict_split(m, files, E, a, torch.device("cpu"))
    new = pd.DataFrame({"feed_id": p["feed_id"], "item_id": p["item_id"], "s1": p["score"]})
    old = pd.read_parquet(R / run / "val_pred.parquet")
    j = new.merge(old, on=["feed_id", "item_id"])
    print(f"{run:12s} строк {len(j)}  corr {np.corrcoef(j.s1, j.score)[0, 1]:.6f}  max|d| {np.abs(j.s1 - j.score).max():.4f}", flush=True)
