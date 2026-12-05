import os, sys, json
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq
from common import parts, L
D2 = r"D:/avitoTech/val2"
fs = parts(D2, "train"); print(len(fs), fs[0].name)
print(open(D2 + "/train/item_embeddings/data.meta").read())
t = pq.read_table(fs[0]); print(t.schema.names, len(t))
het, hsrc, hidx = L(t["history__event_type"]), L(t["history__event_source"]), L(t["history__item_id__embedding_idx"])
et, src, ix = het.flat(), hsrc.flat(), hidx.flat()
print("hist len mean", het.lens().mean(), "cand mean", L(t["item_id"]).lens().mean())
print("et counts", np.unique(et, return_counts=True)); print("src counts", np.unique(src, return_counts=True))
print("share et1&src1", ((et==1)&(src==1)).mean(), "emb idx<0", (ix<0).mean(), "min idx", ix.min(), "max", ix.max())
ci = L(t["item_id__embedding_idx"]).flat(); print("cand idx min", ci.min(), "max", ci.max())
print("pos" in t.schema.names, t.schema.field("user_embedding").type, t.schema.field("f1").type)
m = np.load(D2 + "/meta.npz"); print("q>0.9", (m["q"]>0.9).sum(), "days", np.unique(m["day"], return_counts=True))
print(json.loads(open(r"D:/avitoTech/competition/competition/val/item_embeddings/data.meta").read()))
