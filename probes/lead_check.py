"""Проверка сборки признаков --lead в батче (nn_rank.Block.make): доля с будущим показом и средние признаки у кликнутых и некликнутых.
train (файл 0, случайное окно), val (окно day и full), test (окно до конца 29.09). У кликнутых 10·Δf5 должен быть заметно выше."""
import sys

import numpy as np

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
n.load_lead()
NAMES = ["has", "log1p n", "10·Δf5 первого", "log1p ч до первого", "10·Δf5 последнего", "log1p(окно)/5"]


def check(split, f, rng, mode="day"):
    n.LEAD_VAL = mode
    E = n.load_embeddings(D, split, False)
    blk = n.Block(f, E, 256)
    blk.ld_rng = rng
    feeds_all = blk.batches(12000, 256, False, None)[:40]
    X, Y = [], []
    for feeds in feeds_all:
        b = blk.make(feeds)
        m = b["c_mask"]
        X.append(b["c_lead"][m])
        if "target" in b:
            Y.append(b["target"][m] > 0)
    X = np.concatenate(X)
    print(f"\n{split} ({mode}{', случайное окно' if rng is not None else ''}): строк {len(X)}, с будущим показом в окне {X[:, 0].mean():.3f}, "
          f"окно нет {np.mean(X[:, 5] == 0):.3f}", flush=True)
    if Y:
        Y = np.concatenate(Y)
        h = X[:, 0] > 0
        for k, nm in enumerate(NAMES):
            print(f"  {nm:20s} клик {X[Y & h, k].mean():+.4f}  без клика {X[~Y & h, k].mean():+.4f}  (среди строк с будущим)", flush=True)
        print(f"  CTR: с будущим {Y[h].mean():.4f}, без {Y[~h].mean():.4f}", flush=True)


check("train", parts(D, "train")[0], np.random.default_rng(0))
check("val", parts(D, "val")[0], None, "day")
check("val", parts(D, "val")[0], None, "full")
check("test", parts(D, "test")[0], None)
