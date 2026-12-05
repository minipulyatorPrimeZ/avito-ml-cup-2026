#!/usr/bin/env python3
"""Скор и prod-голова лучшей сети для ВСЕХ файлов train (09.11): нужны, чтобы находить рандомизированные ленты
(организаторы подтвердили, что они есть в train; в них pos не согласован со скором боевого ранкера).
Выход: D:\avitoTech\feats\trprod\<файл>.parquet (feed_id, item_id, score, prod), файл за файлом, готовое пропускается.
Сеть не видит pos на входе; prod-голова учится предсказывать порядок по признакам. ~10 мин GPU.
  python 17_train_prod.py [run]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import nn_rank as n
from common import parts

DATA = Path(r"D:\avitoTech\competition\competition")
OUT = Path(r"D:\avitoTech\feats\trprod")
run = Path("runs") / (sys.argv[1] if len(sys.argv) > 1 else "nn_cv_e12")
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
dev = torch.device("cuda")
cfg, sd, info = n.load_ckpt(run, "best")
n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
n.need_pop(cfg, DATA, ["train"])
model = n.build_model(cfg).to(dev)
model.load_state_dict(sd)
args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=True)
E = n.load_embeddings(DATA, "train", True)
files = parts(DATA, "train")
print(f"{info}; файлов {len(files)}", flush=True)
tl = time.time()
for k, f in enumerate(files):
    if (OUT / f.name).exists():
        continue
    p = n.predict_split(model, [f], E, args, dev)
    t = pa.table({"feed_id": pa.array(p["feed_id"].astype(np.int32)), "item_id": pa.array(p["item_id"].astype(np.int32)),
                  "score": pa.array(p["score"].astype(np.float32)), "prod": pa.array(p["prod"].astype(np.float32))})
    tmp = OUT / (f.stem + ".tmp")
    pq.write_table(t, tmp)
    os.replace(tmp, OUT / f.name)
    if time.time() - tl > 60:
        print(f"[{time.time() - t0:6.0f}s] файл {k + 1}/{len(files)}", flush=True)
        tl = time.time()
print(f"[{time.time() - t0:6.0f}s] готово", flush=True)
