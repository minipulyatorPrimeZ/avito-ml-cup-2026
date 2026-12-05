#!/usr/bin/env python3
"""Оценка готовой сети на val с изменёнными параметрами входа (TTA-варианты), без перезаписи файлов запуска.
  python tta.py runs\nn_pair12_e12 tag pair_topk=12 pair_last=6 [hmax=128] [--cpu] [--window 3]
Пишет runs\<имя>\val_pred_<tag>.parquet и печатает NDCG всего и по дням 16 / 18."""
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
ap.add_argument("tag")
ap.add_argument("kv", nargs="*")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--window", type=int, default=None)
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
data = r"D:\avitoTech\competition\competition"
dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
if a.cpu:
    torch.set_num_threads(4)
cfg, sd, info = n.load_ckpt(a.run, a.ckpt)
for kv in a.kv:
    k, v = kv.split("=")
    old = cfg.get(k)
    cfg[k] = type(old)(v) if old is not None and not isinstance(old, bool) else (v == "1" if isinstance(old, bool) else int(v))
    print(f"  {k}: {old} -> {cfg[k]}")
n.set_ist_eval_window(a.window if a.window else cfg.get("ist_eval_window", 3))
model = n.build_model(cfg).to(dev)
model.load_state_dict(sd)
model.eval()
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
out = a.run / f"val_pred_{a.tag}.parquet"
pq.write_table(pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                         "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)}), str(out) + ".tmp")
import os  # noqa: E402
os.replace(str(out) + ".tmp", out)
print(f"{a.run.name} {a.tag} ({info}): " + ", ".join(res), flush=True)
