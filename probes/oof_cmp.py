"""NDCG сетей на 32 не виденных файлах train (oof_train), парные разницы по лентам; отдельно случайные ленты (q>0.9)."""
import sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
F = Path(r"D:\avitoTech\feats\train")
files = sorted(F.glob("*.parquet"))
cols = pq.ParquetFile(files[0]).schema_arrow.names
assert "target" in cols, cols[:20]
t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "item_id", "target"]) for f in files])
fe, it, y = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy(), t.column("target").to_numpy()
key = fe.astype(np.int64) * (1 << 31) + it.astype(np.int64)
o = np.argsort(key); key, fe, y = key[o], fe[o], y[o]
z = np.load(r"D:\avitoTech\feats\rnd.npz"); qf = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
res = {}
for r in sys.argv[1:]:
    p = pa.concat_tables([pq.read_table(f, columns=["feed_id", "item_id", "score"]) for f in sorted((Path("runs") / r / "oof_train").glob("*.parquet"))])
    k = p.column("feed_id").to_numpy().astype(np.int64) * (1 << 31) + p.column("item_id").to_numpy().astype(np.int64)
    oo = np.argsort(k)
    assert len(k) == len(key) and (k[oo] == key).all(), r
    f1, nd = ndcg_per_feed(fe, p.column("score").to_numpy()[oo], y)
    res[r] = nd
q = np.array([qf[x] for x in f1.tolist()])
print(f"лент {len(f1):,}; случайных (q>0.9) {int((q > 0.9).sum()):,}, ранкер (q<0.05) {int((q < 0.05).sum()):,}")
b = sys.argv[1]
for r in sys.argv[1:]:
    d = res[r] - res[b]
    s = f"{r:16s} все {res[r].mean():.4f}  случайные {res[r][q > 0.9].mean():.4f}  ранкер {res[r][q < 0.05].mean():.4f}"
    if r != b:
        s += f" | к {b}: все {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}; случайные {d[q > 0.9].mean():+.4f} ± {d[q > 0.9].std() / np.sqrt((q > 0.9).sum()):.4f}; ранкер {d[q < 0.05].mean():+.4f} ± {d[q < 0.05].std() / np.sqrt((q < 0.05).sum()):.4f}"
    print(s, flush=True)
