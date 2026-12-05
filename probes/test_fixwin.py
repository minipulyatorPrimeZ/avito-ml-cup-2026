"""02.12: --lead-fixwin — окно канала по хешу feed_id одинаково при обучении (ld_rng задан) и у учителя (LEAD_FIXWIN_ALL), детерминировано."""
import sys
import numpy as np
sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as m
DATA = r"D:\avitoTech\competition\competition"
cfg = dict(lead=True, lead_dir=r"D:\avitoTech\feats\lead_rnd", istat=True, covis=True, arch="hz", pair_cv=True)
m.need_pop(cfg, DATA, ["train"])
E = m.load_embeddings(DATA, "train", True)
f = sorted((m.Path(DATA) / "train" / "impressions").glob("*.parquet"))[1]
def get(fix, fall, rng):
    m.LEAD_FIXWIN, m.LEAD_FIXWIN_ALL = fix, fall
    blk = m.Block(f, E, 256, "train")
    if rng is not None:
        blk.ld_rng = np.random.default_rng(rng)
    return blk.make(np.arange(400))["c_lead"]
a = get(True, False, 1)    # обучение, эпоха с rng 1
b = get(True, False, 2)    # обучение, другая эпоха
c = get(True, True, None)  # учитель
d = get(False, False, 1)   # старый режим
e = get(False, False, 2)
print("fixwin: эпохи равны", np.array_equal(a, b), "| учитель = обучение", np.array_equal(a, c))
print("старый: эпохи различаются", not np.array_equal(d, e), "| доля ненулевых признаков fixwin / старый", (a != 0).mean().round(3), (d != 0).mean().round(3))
assert np.array_equal(a, b) and np.array_equal(a, c) and not np.array_equal(d, e)
print("FIXWIN OK")
