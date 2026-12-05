"""21.11 H16: пользуется ли учитель привилегированным входом? На лентах train (дни <= 8) с входом: NDCG со входом и с нулями
(в выборке обучения — для масштаба, не для отбора). Сравнение с постфактум-оракулом 12.11 (+0.0141 поверх OOF).
  python futin_usage.py far_futin [far_futin_s22] [--files 6]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--files", type=int, default=6)
a = ap.parse_args()
DATA = r"D:\avitoTech\competition\competition"
dev = torch.device("cpu")          # GPU занят очередью — только CPU
torch.set_num_threads(4)


def ndcg(scores, y):
    if y.sum() == 0:
        return None
    o = np.argsort(-scores, kind="stable")
    g = y[o].astype(np.float64)
    disc = 1.0 / np.log2(np.arange(2, len(y) + 2))
    ideal = disc[: int(y.sum())].sum()
    return float((g * disc).sum() / ideal)


n.load_fut_in(8)
n.FUT_IN_EVAL = True
E = None
files = [f for i, f in enumerate(parts(DATA, "train")) if i % 85 == 1][: a.files]
for run in a.runs:
    cfg, sd, info = n.load_ckpt(Path(r"D:\avitoTech\competition\runs") / run, "best")
    assert cfg.get("fut_in"), run
    model = n.build_model(cfg).to(dev)
    model.load_state_dict(sd)
    model.eval()
    n.need_pop(cfg, DATA, ["train"])
    if E is None:
        E = n.load_embeddings(DATA, "train", True)
    res = {"z": [], "0": []}
    with torch.no_grad():
        for b in n.batch_stream(files, E, cfg["hmax"], 24000, 256, False, 0, day_max=8):
            if "futx" not in b:
                continue
            has = np.isfinite(b["futx"][..., 0]).any(1)
            if not has.any():
                continue
            tb = n.to_dev(b, dev)
            rz = model(tb).float().cpu().numpy()
            tb.pop("futx")
            r0 = model(tb).float().cpu().numpy()
            for i in np.where(has)[0]:
                m = b["c_mask"][i]
                y = b["target"][i][m]
                vz, v0 = ndcg(rz[i][m], y), ndcg(r0[i][m], y)
                if vz is not None:
                    res["z"].append(vz)
                    res["0"].append(v0)
    z, o = np.array(res["z"]), np.array(res["0"])
    d = z - o
    print(f"{run} ({info}): лент со входом {len(z)}; NDCG со входом {z.mean():.4f}, с нулями {o.mean():.4f}, "
          f"разница {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)
