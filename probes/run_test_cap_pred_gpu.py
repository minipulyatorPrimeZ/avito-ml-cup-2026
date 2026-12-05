"""19.11: эмуляция дней привата на паблике. Пересчёт сетей с каналом будущего на test, где окно будущего ленты обрезано:
  cap K — будущее не дальше конца (день ленты + K): K = 0 — как у лент 29.09 (только остаток своего дня), K = 1 — как у лент 28.09.
Паблик (26.09 + утро 27.09) такой подмены видит ленты в положении привата -> судья состава для привата на распределении test.
CPU (видеокарта занята очередью), 4 потока, приоритет ниже обычного. Только test. Выход: runs\\<сеть>_tc<K>\\submission.parquet.
Проверка: --sanity <сеть> пересчитывает без обрезки и сравнивает с runs\\<сеть>\\submission.parquet.
  python run_test_cap_pred.py --caps 0,1 --nets a,b,c [--sanity a]"""
import argparse
import ctypes
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:  # noqa: BLE001
    pass
torch.set_num_threads(4)  # GPU-вариант 05.12
R = Path(r"D:\avitoTech\competition\runs")
DATA = n.find_root(Path(r"D:\avitoTech\competition\competition"))
ORIG = n.lead_avail
CAP = {"v": None}


def lead_avail_cap(ts, split):
    av = ORIG(ts, split)
    if split != "test" or CAP["v"] is None:
        return av
    d = (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702
    end = (np.minimum(23, d + CAP["v"]) + 20702 + 1) * 86400 - 3 * 3600
    return np.minimum(av, np.clip((end - ts.astype(np.int64)) / 3600.0, 0.0, None)).astype(av.dtype)


n.lead_avail = lead_avail_cap
E = {}


def predict(net, cap, dst):
    cfg, sd, info = n.load_ckpt(R / net, "best")
    assert cfg.get("lead"), f"{net}: сеть без --lead"
    cfg["fp32_sim"] = True
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = n.build_model(cfg).to(torch.device("cuda"))
    model.load_state_dict(sd)
    n.need_pop(cfg, DATA, ["test"])
    if "test" not in E:
        E["test"] = n.load_embeddings(DATA, "test", True)
    CAP["v"] = cap
    args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
    n.log(f"{net}: test, окно будущего {'без обрезки' if cap is None else f'до конца дня ленты + {cap}'} ({info}) -> {dst}")
    p = n.predict_split(model, n.parts(DATA, "test"), E["test"], args, torch.device("cuda"))
    dst.mkdir(exist_ok=True)
    n.write_test(DATA, p, dst / "submission.parquet")
    return p


def key_scores(path):
    t = pq.read_table(path).to_pandas()
    k = t.feed_id.values.astype(np.int64) * 2 ** 32 + t.item_id.values
    o = np.argsort(k)
    return k[o], t.score.values[o].astype(np.float64)


ap = argparse.ArgumentParser()
ap.add_argument("--caps", default="0,1")
ap.add_argument("--nets", required=True)
ap.add_argument("--sanity", default="")
a = ap.parse_args()
if a.sanity:
    dst = R / (a.sanity + "_tcnone")
    if not (dst / "submission.parquet").exists():
        predict(a.sanity, None, dst)
    k1, s1 = key_scores(R / a.sanity / "submission.parquet")
    k2, s2 = key_scores(dst / "submission.parquet")
    assert np.array_equal(k1, k2)
    n.log(f"проверка {a.sanity}: corr {np.corrcoef(s1, s2)[0, 1]:.6f}, max |Δ| {np.abs(s1 - s2).max():.4f}, ср |Δ| {np.abs(s1 - s2).mean():.5f}")
for cap in [int(x) for x in a.caps.split(",")]:
    for net in a.nets.split(","):
        dst = R / f"{net}_tc{cap}"
        if (dst / "submission.parquet").exists():
            n.log(f"{dst.name}: готово")
            continue
        dst.mkdir(exist_ok=True)
        for f in ("config.json",):
            if (R / net / f).exists() and not (dst / f).exists():
                shutil.copy(R / net / f, dst / f)
        predict(net, cap, dst)
        if (R / net / "val_pred.parquet").exists() and not (dst / "val_pred.parquet").exists():
            shutil.copy(R / net / "val_pred.parquet", dst / "val_pred.parquet")   # val и так «свой день» (= cap 0); для blend_eq
n.log("готово")
