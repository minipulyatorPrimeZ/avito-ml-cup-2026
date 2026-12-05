#!/usr/bin/env python3
"""Оценка готовой сети на val при заданном окне статистик istat/covis (без перезаписи файлов запуска).
Окно 3 = статистики по всему train (отставание от val 3–5 дней), окно 2 = A+B (8–10 дней, как у теста).
Пишет runs\\<имя>\\val_pred_w<окно>.parquet и печатает NDCG всего и по дням 16 / 18.
  python eval_window.py runs\\near_w2_base 3 [best|last]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import ndcg, parts  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("window", type=int, choices=[2, 3])
ap.add_argument("ckpt", nargs="?", default="best")
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
data = r"D:\avitoTech\competition\competition"
dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
if a.cpu:
    torch.set_num_threads(4)
cfg, sd, info = n.load_ckpt(a.run, a.ckpt)
n.set_ist_eval_window(a.window)
model = n.build_model(cfg).to(dev)
model.load_state_dict(sd)
n.need_pop(cfg, data, ["val"])
args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=dev.type == "cuda")
E = n.load_embeddings(data, "val", True)
p = n.predict_split(model, parts(data, "val"), E, args, dev)
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "timestamp"]) for f in parts(data, "val")])
fd = t.column("feed_id").to_numpy()
day = dict(zip(fd.tolist(), ((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702).tolist()))
dd = np.array([day[x] for x in p["feed_id"].tolist()])
res = [f"всего {ndcg(p['feed_id'], p['score'], p['target']):.5f}"]
for d in (16, 18):
    m = dd == d
    res.append(f"день {d} {ndcg(p['feed_id'][m], p['score'][m], p['target'][m]):.5f}")
pq.write_table(pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                         "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)}),
               a.run / f"val_pred_w{a.window}.parquet")
print(f"{a.run.name} окно {a.window} ({info}): " + ", ".join(res), flush=True)
