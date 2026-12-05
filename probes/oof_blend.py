"""Бленды ближних сетей на 32 не виденных файлах train (oof_train), отдельно случайные ленты (по q из feats/rnd.npz).
Спецификация: a+b+c = сумма z-score в ленте. Пары «X : Y» -> разница X - Y по лентам.
  python oof_blend.py "nn_cv_e12+nn_cv_e16:nn_cv_e12" ..."""
import sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
F = Path(r"D:\avitoTech\feats\train")
files = sorted(F.glob("*.parquet"))
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "item_id", "target"]) for f in files])
fe, it, y = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy(), t.column("target").to_numpy()
key = fe.astype(np.int64) * (1 << 31) + it.astype(np.int64)
o = np.argsort(key); key, fe, y = key[o], fe[o], y[o]
start = np.r_[0, np.flatnonzero(fe[1:] != fe[:-1]) + 1]
lens = np.diff(np.r_[start, len(fe)])
gid = np.repeat(np.arange(len(start)), lens)
z = np.load(r"D:\avitoTech\feats\rnd.npz")
ii = np.searchsorted(z["feed_id"], fe[start]); q = z["q"][ii]
assert (z["feed_id"][ii] == fe[start]).all()
cache = {}
def zs(r):
    if r not in cache:
        p = pa.concat_tables([pq.read_table(f, columns=["feed_id", "item_id", "score"]) for f in sorted((Path("runs") / r / "oof_train").glob("*.parquet"))])
        k = p.column("feed_id").to_numpy().astype(np.int64) * (1 << 31) + p.column("item_id").to_numpy().astype(np.int64)
        oo = np.argsort(k)
        assert len(k) == len(key) and (k[oo] == key).all(), r
        s = p.column("score").to_numpy().astype(np.float64)[oo]
        m = np.bincount(gid, s) / lens
        v = np.bincount(gid, (s - m[gid]) ** 2) / lens
        cache[r] = (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)
    return cache[r]
def nd(spec):
    s = sum(zs(r) for r in spec.split("+"))
    return ndcg_per_feed(fe, s, y)[1]
G = [("случайные q>0.9", q > 0.9), ("q 0.5..0.9", (q >= 0.5) & (q <= 0.9)), ("случайные q>=0.5", q >= 0.5), ("ранкер q<0.05", q < 0.05), ("все", q >= 0)]
print("лент: " + ", ".join(f"{nm} {int(m.sum()):,} (длина {lens[m].mean():.0f})" for nm, m in G), flush=True)
for arg in sys.argv[1:]:
    a, b = arg.split(":")
    da, db = nd(a), nd(b)
    d = da - db
    print(f"{a} − {b}:")
    print("   " + "; ".join(f"{nm} {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(m.sum()):.4f} (ур. {da[m].mean():.4f})" for nm, m in G), flush=True)
