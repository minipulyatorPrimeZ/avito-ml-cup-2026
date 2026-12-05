"""Проверка на известном ответе: сумма парных значений по событиям ленты должна совпасть с агрегатом cv256 из 16_covis.py. И проверка пути данных через Block."""
import sys
from pathlib import Path

sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np
import torch

import nn_rank as n
from common import parts

DATA = Path(r"D:\avitoTech\competition\competition")
CP = Path(r"D:\avitoTech\feats\covis_pair")
CN = Path(r"D:\avitoTech\feats\covis_nn")


def check(split, f, sfx, key):
    z = np.load(CP / split / (f.name + ".npz"))
    x = np.load(CN / split / (f.name + ".npz"))[key].astype(np.float64)
    ptr, v = z["ptr" + sfx], z["v" + sfx].astype(np.float64)
    raw = np.expm1(v) / 1000.0
    s = np.add.reduceat(np.r_[raw, 0.0], ptr[:-1]) * (np.diff(ptr) > 0)
    agg = np.expm1(x[:, 1]) / 1000.0
    m = (agg > 0) | (s > 0)
    ratio = s[m] / np.maximum(agg[m], 1e-9)
    print(f"{split} {key}: кандидатов {len(agg):,}, пар {len(v):,} ({len(v) / len(agg):.2f}/канд.), ненулевых {m.mean():.3f}; corr {np.corrcoef(np.log1p(1000 * s[m]), x[m, 1])[0, 1]:.5f}; отношение сумма/агрегат: медиана {np.median(ratio):.4f}, 1% {np.quantile(ratio, .01):.3f}, 99% {np.quantile(ratio, .99):.3f}; только в одном: {((agg > 0) != (s > 0)).sum()}", flush=True)


check("val", parts(DATA, "val")[0], "2", "x2")
check("val", parts(DATA, "val")[0], "3", "x3")
check("test", parts(DATA, "test")[0], "3", "x3")
trf = parts(DATA, "train")[100]
check("train", trf, "", "x")
cfg = {"d": 128, "layers": 2, "hist_layers": 1, "heads": 4, "dropout": 0.1, "hmax": 256, "aux_pos": 0.3, "aux_next": 0, "istat": True, "covis": True, "hist_norm": True, "arch": "pair", "pair_topk": 32, "pair_last": 16, "pair_cv": True}
n.set_ist_eval_window(2)
n.need_pop(cfg, DATA, ["train"])
E = n.load_embeddings(DATA, "train", False)
m = n.build_model(cfg)
got = 0
for b, fi in n.batch_stream([trf], E, 256, 12000, 256, False, 0, with_file=True):
    got += 1
    if got < 4:
        continue
    pm = b["pair_cv"]
    print("батч", pm.shape, "непустых пар", int((pm > 0).sum()), "значения", float(pm[pm > 0].min()) if (pm > 0).any() else None, float(pm.max()))
    # сверка с агрегатом на батче
    agg = np.expm1(b["c_cv"][:, :, 1]) / 1000.0
    s = (np.expm1(pm) / 1000.0).sum(-1)
    mk = (agg > 0) | (s > 0)
    print("батч: corr суммы пар и агрегата", np.corrcoef(np.log1p(1000 * s[mk]), np.log1p(1000 * agg[mk]))[0, 1] if mk.sum() > 2 else None, "пар за пределами маски истории:", int(((pm > 0) & ~b["h_mask"][:, None, :]).sum()))
    tb = {k: torch.as_tensor(v) for k, v in b.items() if k not in ("feed_id", "item_id")}
    tb["feed_id"], tb["item_id"] = b["feed_id"], b["item_id"]
    rel, prod = m(tb, both=True)
    print("forward ок:", bool(torch.isfinite(rel[tb["c_mask"]]).all()))
    break
