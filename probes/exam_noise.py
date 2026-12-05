"""Неустранимый шум просмотра: на случайных лентах train (q > 0.9, не виденные сетью файлы) сравнить NDCG сети по rel
и по rel + b(pos) (выученная кривая просмотра). Разница = сколько NDCG стоит незнание позиции, которой в val/test нет."""
import sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts
DATA = r"D:\avitoTech\competition\competition"
F = Path(r"D:\avitoTech\feats\train")
names = {p.name for p in F.glob("*.parquet")}
files = [p for p in parts(DATA, "train") if p.name in names]
t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "pos", "target"]) for p in files])
fe = np.repeat(t.column("feed_id").to_numpy(), t.column("item_id").combine_chunks().value_lengths().to_numpy())
it = t.column("item_id").combine_chunks().values.to_numpy()
pos = np.clip(t.column("pos").combine_chunks().values.to_numpy().astype(np.int64), 0, 300)
y = t.column("target").combine_chunks().values.to_numpy()
k = fe.astype(np.int64) * (1 << 31) + it
o = np.argsort(k); k, fe, pos, y = k[o], fe[o], pos[o], y[o]
z = np.load(r"D:\avitoTech\feats\rnd.npz")
st = np.r_[0, np.flatnonzero(fe[1:] != fe[:-1]) + 1]
q = z["q"][np.searchsorted(z["feed_id"], fe[st])]
qr = np.repeat(q, np.diff(np.r_[st, len(fe)]))
for r in ("nn_pair12_e12", "nn_cv_e12"):
    p = pa.concat_tables([pq.read_table(x, columns=["feed_id", "item_id", "score"]) for x in sorted((Path("runs") / r / "oof_train").glob("*.parquet"))])
    kk = p.column("feed_id").to_numpy().astype(np.int64) * (1 << 31) + p.column("item_id").to_numpy()
    oo = np.argsort(kk); assert (kk[oo] == k).all()
    s = p.column("score").to_numpy().astype(np.float64)[oo]
    b = torch.load(Path("runs") / r / "model.pt", map_location="cpu", weights_only=False)["state_dict"]["pos_bias.weight"].numpy().ravel()
    for nm, m in (("q>0.9", qr > 0.9), ("ранкер q<0.05", qr < 0.05)):
        _, n0 = ndcg_per_feed(fe[m], s[m], y[m])
        _, n1 = ndcg_per_feed(fe[m], s[m] + b[pos[m]], y[m])
        _, n2 = ndcg_per_feed(fe[m], -pos[m].astype(np.float64), y[m])
        d = n1 - n0
        print(f"{r} {nm}: лент {len(n0):,}; по rel {n0.mean():.4f}; rel + b(pos) {n1.mean():.4f} (знание позиции {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}); только порядок pos {n2.mean():.4f}", flush=True)
