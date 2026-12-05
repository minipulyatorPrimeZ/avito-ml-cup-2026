"""Дымовой тест --covis: совпадение с пробой, Block на train/val, forward на CPU."""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

import nn_rank as N
from common import parts

DATA = r"D:\avitoTech\competition\competition"
# 1. совпадение с пробой (окно 2 = дальний индекс; проба: cv5 = первые 30 событий, cv30 = все 256)
pr = pq.read_table(r"D:\avitoTech\tmp\covis_far_K256_H256.parquet").to_pandas()
vf = parts(DATA, "val")
xs = np.concatenate([np.load(Path(r"D:\avitoTech\feats\covis_nn\val") / (Path(f).name + ".npz"))["x2"].astype(np.float32) for f in vf])
print("строк", len(xs), len(pr))
a = np.log1p(1000 * pr.cv5.to_numpy())
b = np.log1p(1000 * pr.cv30.to_numpy())
print("макс. расхождение cv30:", np.abs(a - xs[:, 0]).max(), " cv256:", np.abs(b - xs[:, 1]).max())

# 2. Block + forward
N.load_istat()
N.load_covis()
N.set_ist_eval_window(2)
E = np.zeros((200_000_000 // 1000, 128), np.int8)   # фиктивные эмбеддинги: индексы обрежем


class FakeE:
    def __getitem__(self, idx):
        return np.zeros((len(idx), 128), np.int8)


for split, f in (("train", parts(DATA, "train")[0]), ("val", vf[0])):
    blk = N.Block(f, FakeE(), 256)
    bt = blk.make(np.arange(8))
    print(split, "c_cv", bt["c_cv"].shape, "ненулевых cv256:", float((bt["c_cv"][..., 1] > 0).mean()),
          "флаг:", float(bt["c_cv"][..., 3][bt["c_mask"]].mean()))
    cfg = {"d": 32, "layers": 1, "hist_layers": 1, "heads": 2, "dropout": 0.1, "istat": True, "covis": True, "aux_pos": 0.3}
    m = N.build_model(cfg)
    tb = N.to_dev(bt, torch.device("cpu"))
    out = m(tb)
    print("  forward ok:", tuple(out.shape), float(out[tb["c_mask"]].std()))
print("SMOKE OK")
