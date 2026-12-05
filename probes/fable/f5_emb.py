"""F5: эмбеддинг товара в более поздней таблице (test) против таблицы val: связано ли изменение с кликом в val (сверх сети)?"""
import os, sys, json, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts, ndcg_per_feed
D = r"D:\avitoTech\competition\competition"
def emb(split):
    d = os.path.join(D, split, "item_embeddings"); meta = json.load(open(os.path.join(d, "data.meta")))
    return np.fromfile(os.path.join(d, "data.memmap"), dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
def imap(split, hist=True):
    I, X = [], []
    for f in parts(D, split):
        t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx"] + (["history__item_id", "history__item_id__embedding_idx"] if hist else []))
        I.append(t["item_id"].combine_chunks().flatten().to_numpy()); X.append(t["item_id__embedding_idx"].combine_chunks().flatten().to_numpy())
        if hist:
            I.append(t["history__item_id"].combine_chunks().flatten().to_numpy()); X.append(t["history__item_id__embedding_idx"].combine_chunks().flatten().to_numpy())
    I = np.concatenate(I); X = np.concatenate(X)
    u, j = np.unique(I, return_index=True)
    return u, X[j]
Ev, Et = emb("val"), emb("test")
print("таблицы", Ev.shape, Et.shape, Ev.dtype, flush=True)
ut, xt = imap("test")
p = pq.read_table(r"D:\avitoTech\competition\runs\far_leadr_vfull\val_pred.parquet").to_pandas()
rows = []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "item_id__embedding_idx"])
    n = np.diff(t["item_id"].combine_chunks().offsets.to_numpy())
    rows.append(pd.DataFrame({"feed_id": np.repeat(t["feed_id"].to_numpy(), n), "item_id": t["item_id"].combine_chunks().flatten().to_numpy(),
                              "xv": t["item_id__embedding_idx"].combine_chunks().flatten().to_numpy()}))
r = pd.concat(rows, ignore_index=True).drop_duplicates(["feed_id", "item_id"])
p = p.merge(r, on=["feed_id", "item_id"], how="left")
j = np.searchsorted(ut, p.item_id.values); j = np.minimum(j, len(ut) - 1)
intest = ut[j] == p.item_id.values
xv = p.xv.values.astype(np.int64); xtt = xt[j].astype(np.int64)
ok = intest & (xv >= 0) & (xtt >= 0)
a = Ev[np.where(ok, xv, 0)].astype(np.float32); b = Et[np.where(ok, xtt, 0)].astype(np.float32)
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
same = (a == b).all(1)
p["state"] = np.where(~intest, "нет в test", np.where(~ok, "нет эмб", np.where(same, "тот же", np.where(cos > 0.98, "изменён чуть", "изменён сильно"))))
g = p.groupby("feed_id").score
p["pr"] = np.exp(p.score - g.transform("max")); p["pr"] /= p.groupby("feed_id").pr.transform("sum")
npos = p.groupby("feed_id").target.transform("sum")
p["exp"] = p.pr * npos    # ожидаемые клики по сети (softmax в ленте × число кликов)
s = p.groupby("state").agg(rows=("target", "size"), clicks=("target", "sum"), exp=("exp", "sum"))
s["share"] = s.rows / len(p); s["ctr_rel"] = (s.clicks / s.rows) / p.target.mean(); s["fact/exp"] = s.clicks / s.exp
s["se"] = 1 / np.sqrt(s.clicks)
print(s.to_string())
