"""Проверка val2: скоры сети на лентах из компактной копии = скоры на тех же лентах из исходных файлов train."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n
from common import parts
torch.set_num_threads(4)
DATA = r"D:\avitoTech\competition\competition"; V2 = Path(r"D:\avitoTech\val2")
run = Path(r"D:\avitoTech\competition\runs\far_ptc12")
cfg, sd, info = n.load_ckpt(run, "best")
model = n.build_model(cfg); model.load_state_dict(sd); model.eval()
n.need_pop(cfg, DATA, ["train"])
ORIG_C, ORIG_P = n.COVIS_DIR, n.COVIS_PAIR_DIR
meta = np.load(V2 / "meta.npz"); v2set = set(meta["feed_id"].tolist())
def score(blk, mask):
    out = {}
    with torch.no_grad():
        for feeds in blk.batches(24000, 256, False, None, subset=mask):
            b = blk.make(feeds)
            rel, _ = model(n.to_dev(b, torch.device("cpu")), both=True)
            rel = rel.float().numpy(); m = b["c_mask"]
            for r in range(len(feeds)):
                for it, s in zip(b["item_id"][r][m[r]], rel[r][m[r]]):
                    out[(int(b["feed_id"][r]), int(it))] = float(s)
    return out
E_tr = n.load_embeddings(DATA, "train", False)
E_v2 = n.load_embeddings(V2, "train", True)
tot = 0; mx = 0.0
for k in (0, 5):
    f = parts(DATA, "train")[k]
    n.COVIS_DIR, n.COVIS_PAIR_DIR = ORIG_C, ORIG_P
    blk = n.Block(f, E_tr, cfg["hmax"])
    mask = np.array([int(x) in v2set for x in blk.feed_id])
    a = score(blk, mask)
    n.COVIS_DIR, n.COVIS_PAIR_DIR = V2 / "covis_nn", V2 / "covis_pair"
    b2 = n.Block(parts(V2, "train")[0], E_v2, cfg["hmax"])
    want = set(blk.feed_id[mask].tolist())
    m2 = np.array([int(x) in want for x in b2.feed_id])
    assert m2.sum() == mask.sum(), (m2.sum(), mask.sum())
    b = score(b2, m2)
    assert a.keys() == b.keys()
    d = max(abs(a[key] - b[key]) for key in a)
    tot += len(a); mx = max(mx, d)
    print(f"файл {k}: лент {int(mask.sum())}, кандидатов {len(a)}, макс. расхождение скора {d:.2e}", flush=True)
print("OK" if mx < 1e-3 else "РАСХОЖДЕНИЕ", tot, mx)
