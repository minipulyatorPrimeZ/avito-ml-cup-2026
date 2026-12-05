import sys
from pathlib import Path
sys.argv = ["x"]
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np
import nn_rank as n
from common import parts
DATA = Path(r"D:\avitoTech\competition\competition")
cfg = {"istat": True, "covis": True, "pair_cv": True}
n.set_ist_eval_window(2); n.need_pop(cfg, DATA, ["train"])
E = n.load_embeddings(DATA, "train", False)
trf = parts(DATA, "train")[100]
a, r, on, tot = [], [], 0, 0
for k, (b, fi) in enumerate(n.batch_stream([trf], E, 256, 12000, 256, False, 0, with_file=True)):
    if k > 60: break
    c = b["c_emb"].astype(np.float32); h = b["h_emb"].astype(np.float32)
    c /= np.linalg.norm(c, axis=-1, keepdims=True) + 1e-9; h /= np.linalg.norm(h, axis=-1, keepdims=True) + 1e-9
    S = np.einsum("bmd,bhd->bmh", c, h)
    pm = b["pair_cv"]; hm = b["h_mask"][:, None, :]; cm = b["c_mask"][:, :, None]
    ok = (pm > 0) & hm & cm
    a.append(S[ok]); r.append(S[hm & cm & (pm == 0)][::37])
    on += int((pm > 0).sum()); tot += int(((pm > 0) & ~hm).sum())
a, r = np.concatenate(a), np.concatenate(r)
print(f"cos по событиям со связью covis: среднее {a.mean():.3f} (n={len(a):,}); без связи: {r.mean():.3f} (n={len(r):,}); пар вне маски {tot}/{on}")
print("доли cos > 0.8: со связью %.3f, без связи %.3f" % ((a > .8).mean(), (r > .8).mean()))
