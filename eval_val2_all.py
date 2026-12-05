#!/usr/bin/env python3
"""Оценка на val2 всех дальних сетей (runs\\far_*, обученных с --day-max 8), у которых ещё нет val2_pred.parquet.
Один процесс: таблица эмбеддингов val2 загружается один раз. Строки результата дописываются в runs_val2_eval.log.
  python eval_val2_all.py [--only far_a,far_b] [--cpu]"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import ndcg_per_feed, parts  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--v2", default=r"D:\avitoTech\val2", type=Path)
a = ap.parse_args()
assert (a.v2 / "DONE").exists(), f"нет {a.v2}\\DONE — сначала 21_val2.py"
T0 = time.time()
root = Path(__file__).resolve().parent
dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
if a.cpu:
    torch.set_num_threads(4)
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
runs = [root / "runs" / r for r in a.only.split(",") if r] or sorted(p for p in (root / "runs").glob("far_*") if p.is_dir())
m = np.load(a.v2 / "meta.npz")
o = np.argsort(m["feed_id"])
E = None
files = parts(a.v2, "train")
for run in runs:
    if not (run / "model.pt").exists() or (run / "val2_pred.parquet").exists() or "collapsed" in run.name or "aborted" in run.name:
        continue
    cfg, sd, info = n.load_ckpt(run, "best")
    if not (0 <= cfg.get("day_max", -1) <= 8):
        print(f"{run.name}: day_max = {cfg.get('day_max', -1)} — пропуск (сеть видела дни val2)", flush=True)
        continue
    model = n.build_model(cfg).to(dev)
    model.load_state_dict(sd)
    n.need_pop(cfg, r"D:\avitoTech\competition\competition", ["train"])
    n.COVIS_DIR = a.v2 / "covis_nn"
    n.COVIS_PAIR_DIR = a.v2 / "covis_pair"
    n.LEAD_DIR = a.v2 / "lead"                       # --lead: будущие показы для лент val2 (поток train, 26_lead.py)
    if E is None:
        E = n.load_embeddings(a.v2, "train", True)
    args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=dev.type == "cuda")
    p = n.predict_split(model, files, E, args, dev)
    tmp = run / "val2_pred.tmp"
    pq.write_table(pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                             "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)}), tmp)
    os.replace(tmp, run / "val2_pred.parquet")
    f, nd = ndcg_per_feed(p["feed_id"], p["score"], p["target"])
    j = o[np.searchsorted(m["feed_id"][o], f)]
    q, day = m["q"][j], m["day"][j]
    line = (f"[{time.time() - T0:5.0f}s] {run.name} val2 ({info}): все {nd.mean():.5f}, q>0.9 {nd[q > 0.9].mean():.5f}, " +
            ", ".join(f"день {d} {nd[day == d].mean():.5f}" for d in (11, 12, 13)))
    print(line, flush=True)
    with open(root / "runs_val2_eval.log", "a", encoding="utf-8") as fo:
        fo.write(line + "\n")
print(f"[{time.time() - T0:5.0f}s] готово", flush=True)
