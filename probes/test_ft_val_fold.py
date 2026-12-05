"""05.12 проверка --ft-val-fold: обучающий поток val (shuffle) и оценочный (без shuffle) не пересекаются, вместе дают все ленты val,
фолды одного пользователя не делятся, test-поток не меняется."""
import sys
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np
import nn_rank as N

data = N.find_root(r"D:\avitoTech\competition\competition")
va = N.parts(data, "val")[:6]
te = N.parts(data, "test")[:2]
E = N.load_embeddings(data, "val", True)
Et = N.load_embeddings(data, "test", True)


def feeds_users(files, E, shuffle):
    f, u = [], []
    for b in N.batch_stream(files, E, 256, 6000, 64, shuffle, 1):
        f.append(b["feed_id"])
    return np.concatenate(f)


N.VAL_FOLD = None
all_v = np.sort(feeds_users(va, E, False))
t0 = np.sort(feeds_users(te, Et, False))
for k in range(5):
    N.VAL_FOLD = (k, 5)
    tr = np.sort(feeds_users(va, E, True))
    ev = np.sort(feeds_users(va, E, False))
    assert len(np.intersect1d(tr, ev)) == 0, k
    assert np.array_equal(np.sort(np.r_[tr, ev]), all_v), k
    t1 = np.sort(feeds_users(te, Et, False))
    assert np.array_equal(t0, t1)
    print(f"fold {k}: train {len(tr)}, eval {len(ev)} ({len(ev) / len(all_v):.3f})")
# пользователь целиком в одном фолде
import pyarrow.parquet as pq
uid = np.concatenate([pq.read_table(f, columns=["feed_id", "user_id"]).to_pandas().values for f in va])
m = {}
for fid, u in uid:
    if u != 0:
        m.setdefault(u, set()).add(int(N.fold_of(np.array([u]), 5)[0]))
assert all(len(v) == 1 for v in m.values())
print("OK: фолды не пересекаются, покрывают val, test не тронут, пользователь — в одном фолде")
