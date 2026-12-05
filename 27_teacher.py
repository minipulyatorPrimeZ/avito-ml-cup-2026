#!/usr/bin/env python3
"""Мягкая цель для дистилляции ансамбля (--distill в nn_rank.py), 15.11.

Учителя — готовые сети (runs\\<имя>, model.pt). Для каждого файла train: rel каждого учителя на всех кандидатах
(в порядке кандидатов файла), z-score внутри ленты (ddof = 1, как в бленде), сумма по учителям -> <out>\\<файл>.npz["z"]
(NaN — ленты вне --day-max). Предсказания на train — в выборке учителей (как в обычной дистилляции; запоминание сетей мало).
Масштаб логита a: logit = a · zsum, подбор по val (listwise: максимум средней log softmax позитива по лентам) -> meta.json.
Пофайлово и атомарно; готовые файлы пропускаются; в конце DONE.
  python 27_teacher.py --runs runs\\far_f32,runs\\far_f32_s22,runs\\far_f32_s23 --out D:\\avitoTech\\feats\\teach_far --day-max 8
  тест: --device cpu --max-files 2 --out D:\\avitoTech\\tmp\\teach_test"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--data", type=Path, default=Path(r"D:\avitoTech\competition\competition"))
ap.add_argument("--day-max", type=int, default=-1)
ap.add_argument("--ckpt", default="best", choices=["best", "last"])
ap.add_argument("--eval-tokens", type=int, default=24000)
ap.add_argument("--max-bs", type=int, default=256)
ap.add_argument("--device", default="cuda")
ap.add_argument("--max-files", type=int, default=0, help="только первые N файлов (тест)")
ap.add_argument("--heartbeat", type=float, default=120.0)
ap.add_argument("--lead-fixwin", action="store_true", help="окно канала будущего по хешу feed_id, как у ученика nn_rank.py --lead-fixwin")
ap.add_argument("--pool", default="z", choices=["z", "logit"],
                help="z: сумма z-score сетей (как было); logit (02.12): среднее сырых логитов, центрированных в ленте — "
                     "на val правдоподобие кликов −3.7091 против −3.7252 у z (z теряет уверенность ансамбля по лентам)")
ap.add_argument("--part", default="", help="K/N: только файлы с номером ≡ K (mod N) — несколько процессов / GPU параллельно")
args = ap.parse_args()
if args.lead_fixwin:
    n.LEAD_FIXWIN = n.LEAD_FIXWIN_ALL = True
runs = [Path(r) for r in args.runs.split(",")]
out = args.out
out.mkdir(parents=True, exist_ok=True)
dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
amp = dev.type == "cuda"
t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:8.0f}s] {s}", flush=True)


def feed_z(s, off):
    """z-score внутри каждой ленты (сегменты off), ddof = 1; NaN-ленты остаются NaN."""
    nn_ = np.diff(off)
    seg = np.repeat(np.arange(len(nn_)), nn_)
    ok = np.isfinite(s)
    s0 = np.where(ok, s, 0.0).astype(np.float64)
    cnt = np.bincount(seg, ok.astype(np.float64), len(nn_))
    mu = np.bincount(seg, s0, len(nn_)) / np.maximum(cnt, 1)
    var = np.bincount(seg, np.where(ok, (s0 - mu[seg]) ** 2, 0.0), len(nn_)) / np.maximum(cnt - 1, 1)
    z = (s0 - mu[seg]) / (np.sqrt(var)[seg] + 1e-9)
    return np.where(ok, z, np.nan).astype(np.float32)


def feed_center(s, off):
    """--pool logit: сырой логит минус среднее ленты (softmax не меняется); NaN-ленты остаются NaN."""
    nn_ = np.diff(off)
    seg = np.repeat(np.arange(len(nn_)), nn_)
    ok = np.isfinite(s)
    s0 = np.where(ok, s, 0.0).astype(np.float64)
    mu = np.bincount(seg, s0, len(nn_)) / np.maximum(np.bincount(seg, ok.astype(np.float64), len(nn_)), 1)
    return np.where(ok, s0 - mu[seg], np.nan).astype(np.float32)


# ---------------------------------------------------------------- масштаб a по val
if not (out / "meta.json").exists():
    zs = None
    for r in runs:
        t = pd.read_parquet(r / "val_pred.parquet").sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
        g = t.groupby("feed_id").score
        if args.pool == "logit":
            z = (t.score - g.transform("mean")).fillna(0).values / len(runs)
        else:
            z = ((t.score - g.transform("mean")) / (g.transform("std") + 1e-9)).fillna(0).values
        zs = z if zs is None else zs + z
        if r == runs[0]:
            fid, y = t.feed_id.values, t.target.values
    starts = np.r_[0, np.flatnonzero(np.diff(fid)) + 1]
    best = None
    for a in np.round(np.arange(0.05, 1.51, 0.01), 3):
        x = a * zs
        mx = np.maximum.reduceat(x, starts)
        seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(x)]))
        lse = np.log(np.add.reduceat(np.exp(x - mx[seg]), starts)) + mx
        lp = x - lse[seg]
        npos = np.add.reduceat(y.astype(np.float64), starts)
        ll = (np.add.reduceat(np.where(y > 0, lp, 0.0), starts)[npos > 0] / npos[npos > 0]).mean()
        if best is None or ll > best[1]:
            best = (float(a), float(ll))
    meta = {"runs": [str(r) for r in runs], "a": best[0], "val_listwise_ll": best[1], "day_max": args.day_max, "ckpt": args.ckpt,
            "pool": args.pool}
    (out / "meta.json.tmp").write_text(json.dumps(meta, indent=2))
    os.replace(out / "meta.json.tmp", out / "meta.json")
    log(f"масштаб: a = {best[0]:.3f} (средняя log softmax позитива на val {best[1]:.4f})")
meta = json.loads((out / "meta.json").read_text())

# ---------------------------------------------------------------- учителя
# признаки Block — объединение нужд всех учителей (лишние поля сеть не читает); fp32-cos — свой у каждого учителя
models = []
for r in runs:
    cfg, sd, info = n.load_ckpt(r, args.ckpt)
    n.need_pop(cfg, args.data, ["train"])
    m = n.build_model(cfg).to(dev)
    m.load_state_dict(sd)
    m.eval()
    models.append((r.name, bool(cfg.get("fp32_sim", False)), m))
    log(f"учитель {r.name}: {info}")
hmax = n.load_ckpt(runs[0], args.ckpt)[0]["hmax"]

files = list(parts(args.data, "train"))
if args.max_files:
    files = files[:args.max_files]
if args.part:
    pk, pn = (int(x) for x in args.part.split("/"))
    mine = [f for i, f in enumerate(files) if i % pn == pk]
else:
    mine = files
todo = [f for f in mine if not (out / (f.name + ".npz")).exists()]
log(f"файлов train {len(files)}, осталось {len(todo)}; учителей {len(models)}; устройство {dev}")
E = n.load_embeddings(args.data, "train", not args.max_files) if todo else None
q = queue.Queue(maxsize=8)


def worker():
    """Чтение файлов и упаковка батчей в фоне (как batch_stream при обучении)."""
    try:
        for k, f in enumerate(todo):
            blk = n.Block(f, E, hmax)
            sub = (blk.day <= args.day_max) if args.day_max >= 0 else None
            q.put(("start", k, f, len(blk.item), blk.coff))
            for feeds in blk.batches(args.eval_tokens, args.max_bs, False, None, subset=sub):
                r_, c_, src, _, _ = n.pad_index(blk.coff, feeds, 10 ** 6)
                q.put(("batch", blk.make(feeds), r_, c_, src))
            q.put(("end",))
    except Exception as e:  # noqa: BLE001
        q.put(("error", e))
    q.put(None)


threading.Thread(target=worker, daemon=True).start()
t_hb = time.time()
while True:
    it = q.get()
    if it is None:
        break
    if it[0] == "error":
        raise it[1]
    if it[0] == "start":
        _, k, f, nrow, coff = it
        S = [np.full(nrow, np.nan, np.float32) for _ in models]
        tf = time.time()
    elif it[0] == "batch":
        _, b, r_, c_, src = it
        tb = n.to_dev(b, dev)
        with torch.inference_mode():
            for j, (_, f32, m) in enumerate(models):
                n.FP32_SIM = f32
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    rel, _ = m(tb, both=True)
                S[j][src] = rel.float().cpu().numpy()[r_, c_]
    else:
        zsum = None
        for s in S:
            z = feed_center(s, coff) / len(S) if args.pool == "logit" else feed_z(s, coff)
            zsum = z if zsum is None else zsum + z
        tmp = out / (f.name + ".tmp.npz")
        np.savez(tmp, z=zsum)
        os.replace(tmp, out / (f.name + ".npz"))
        if time.time() - t_hb >= args.heartbeat or k == 0 or k == len(todo) - 1:
            el = time.time() - t0
            log(f"файл {k + 1}/{len(todo)} {f.name}: {time.time() - tf:.0f}s, покрыто {np.isfinite(zsum).mean():.3f}; "
                f"осталось ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} мин")
            t_hb = time.time()
if all((out / (f.name + ".npz")).exists() for f in files):   # при --part DONE пишет последний закончивший процесс
    (out / "DONE").write_text(json.dumps({"files": len(files), "max_files": args.max_files, "pool": args.pool}))
    log(f"готово: {out}")
else:
    log(f"часть {args.part} готова; остальные файлы — у других процессов")
