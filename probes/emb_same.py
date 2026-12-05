"""Одинаков ли эмбеддинг одного товара в таблицах val и test (если нет — объявление менялось: возможный сигнал)."""
import sys, json
import numpy as np, pyarrow.parquet as pq
from pathlib import Path
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
DATA = Path(r"D:\avitoTech\competition\competition")
def table(split):
    d = DATA / split / "item_embeddings"; meta = json.loads((d / "data.meta").read_text())
    return np.fromfile(d / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
def items(split):
    it, ix, ts = [], [], []
    for f in parts(str(DATA), split):
        t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx", "timestamp"])
        c = t.column("item_id").combine_chunks(); ln = np.diff(c.offsets.to_numpy())
        it.append(c.values.to_numpy()); ix.append(t.column("item_id__embedding_idx").combine_chunks().values.to_numpy()); ts.append(np.repeat(t.column("timestamp").to_numpy(), ln))
    it, ix, ts = np.concatenate(it), np.concatenate(ix), np.concatenate(ts)
    m = ix >= 0
    u, first = np.unique(it[m], return_index=True)
    # все индексы одного товара внутри части одинаковы?
    o = np.argsort(it[m], kind="stable"); a, b = it[m][o], ix[m][o]
    multi = (a[1:] == a[:-1]) & (b[1:] != b[:-1])
    print(f"{split}: товаров с эмбеддингом {len(u):,}; пар соседних строк одного товара с РАЗНЫМ индексом внутри части: {int(multi.sum()):,}")
    if multi.sum():
        E = table(split); i = np.flatnonzero(multi)[:200000]
        same = (E[b[i]] == E[b[i + 1]]).all(1)
        print(f"   из них эмбеддинг совпадает побайтно: {same.mean():.4f}")
    return u, ix[m][first]
uv, iv = items("val"); ut, itx = items("test")
Ev, Et = table("val"), table("test")
c, a, b = np.intersect1d(uv, ut, return_indices=True)
ev, et = Ev[iv[a]].astype(np.float32), Et[itx[b]].astype(np.float32)
eq = (ev == et).all(1)
cos = (ev * et).sum(1) / (np.linalg.norm(ev, axis=1) * np.linalg.norm(et, axis=1) + 1e-9)
print(f"товаров и в val, и в test: {len(c):,}; эмбеддинг побайтно одинаков: {eq.mean():.4f}; cos у различающихся: медиана {np.median(cos[~eq]) if (~eq).any() else float('nan'):.4f}, 5% {np.quantile(cos[~eq], 0.05) if (~eq).any() else float('nan'):.4f}")
