#!/usr/bin/env python3
"""Оценка ДАЛЬНЕЙ сети (обученной с --day-max 8) на val2 — случайных лентах train дней 11–13 (21_val2.py).
Пишет runs\\<имя>\\val2_pred.parquet (feed_id, item_id, target, score) и печатает NDCG: все ленты, q > 0.9, по дням.
Сравнение сетей по лентам: paired_v2.py.
  python eval_val2.py runs\\far_ptc12 [best|last] [--cpu]"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import ndcg_per_feed, parts  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("ckpt", nargs="?", default="best")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--force", action="store_true", help="оценить, даже если сеть училась не только на днях 0–8 (ленты val2 она тогда видела)")
ap.add_argument("--v2", default=r"D:\avitoTech\val2", type=Path)
ap.add_argument("--lead-sub", default="lead", help="--lead: папка признаков будущего внутри val2 (lead — поток train; lead_rnd — только случайные ленты)")
ap.add_argument("--tag", default="", help="суффикс файла предсказаний: val2_pred_<tag>.parquet")
ap.add_argument("--lead-cap", type=int, default=-1, help="--lead: будущее не дальше конца (свой день + K); 0 — аналог 29.09, 1 — 28.09")
a = ap.parse_args()
assert (a.v2 / "DONE").exists(), f"нет {a.v2}\\DONE — сначала 21_val2.py"
dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
if a.cpu:
    torch.set_num_threads(4)
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
cfg, sd, info = n.load_ckpt(a.run, a.ckpt)
dm = cfg.get("day_max", -1)
if not (0 <= dm <= 8) and not a.force:
    raise SystemExit(f"{a.run.name}: day_max = {dm}; val2 — дни 11–13, сеть должна быть обучена с --day-max 8 (или --force)")
model = n.build_model(cfg).to(dev)
model.load_state_dict(sd)
n.need_pop(cfg, r"D:\avitoTech\competition\competition", ["train"])
n.COVIS_DIR = a.v2 / "covis_nn"                 # строки covis для лент val2 (те же значения, что в feats\covis_nn\train)
n.COVIS_PAIR_DIR = a.v2 / "covis_pair"
n.LEAD_CAP = a.lead_cap if a.lead_cap >= 0 else None
n.LEAD_DIR = a.v2 / a.lead_sub                     # --lead: будущие показы для лент val2 (поток train, 26_lead.py)
E = n.load_embeddings(a.v2, "train", True)
args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=dev.type == "cuda")
p = n.predict_split(model, parts(a.v2, "train"), E, args, dev)
tmp = a.run / "val2_pred.tmp"
pq.write_table(pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                         "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)}), tmp)
os.replace(tmp, a.run / ("val2_pred" + ("" if a.ckpt == "best" else f"_{a.ckpt}") + (f"_{a.tag}" if a.tag else "") + ".parquet"))
m = np.load(a.v2 / "meta.npz")
f, nd = ndcg_per_feed(p["feed_id"], p["score"], p["target"])
o = np.argsort(m["feed_id"])                  # meta идёт в порядке файлов, не по feed_id
j = o[np.searchsorted(m["feed_id"][o], f)]
assert (m["feed_id"][j] == f).all()
q, day = m["q"][j], m["day"][j]
res = [f"все {nd.mean():.5f} ({len(nd):,} лент)", f"q>0.9 {nd[q > 0.9].mean():.5f} ({int((q > 0.9).sum()):,})"]
for d in np.unique(day):
    res.append(f"день {d} {nd[day == d].mean():.5f}")
print(f"{a.run.name} val2 ({info}): " + ", ".join(res), flush=True)
