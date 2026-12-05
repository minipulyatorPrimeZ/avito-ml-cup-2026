#!/usr/bin/env python3
"""Папка признаков для бустинга из 13_cpop.py: честная популярность в своём периоде (без утечки своего клика).
Для каждого файла D:\\avitoTech\\feats\\{train,val,test}\\*.parquet (те же строки, тот же порядок):
  cp_ch, cp_cc (log1p счётчиков), cp_ch_rk, cp_cc_rk (ранг в ленте), cp_ch_z, cp_cc_z (z-score в ленте).
  python 13b_cpop_feats.py   ->   D:\\avitoTech\\feats\\cpop"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import parts  # noqa: E402

spec = importlib.util.spec_from_file_location("nf", HERE / "08_nnfeat.py")
NF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NF)

DATA = r"D:\avitoTech\competition\competition"
FEATS = Path(r"D:\avitoTech\feats")
OUT = FEATS / "cpop"
z = np.load(FEATS / "cpop.npz")
n_tbl = sum(1 for k in z.files if k.startswith("tbl_keys_"))
TB = [(z[f"tbl_keys_{k}"].astype(np.int64), z[f"tbl_ch_{k}"].astype(np.float32), z[f"tbl_cc_{k}"].astype(np.float32)) for k in range(n_tbl)]
train_tbl, val_tbl, test_tbl = z["train_tbl"], int(z["val_tbl"][0]), int(z["test_tbl"][0])
test_ref = np.sort(z["test_ref"].astype(np.int64))


def parity(u):
    u = np.asarray(u).astype(np.uint64)
    return ((((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) >> np.uint64(7)) & np.uint64(1)).astype(np.int64)


def feed_meta(split):
    fid, ts = [], []
    for f in parts(DATA, split):
        t = pq.read_table(f, columns=["feed_id", "timestamp"])
        fid.append(t.column("feed_id").to_numpy().astype(np.int64))
        ts.append(t.column("timestamp").to_numpy().astype(np.int64))
    fid, ts = np.concatenate(fid), np.concatenate(ts)
    o = np.argsort(fid)
    return fid[o], ts[o]


tmp = FEATS / "cpop.tmp"
if tmp.exists():
    shutil.rmtree(tmp)
for split in ["train", "val", "test"]:
    mf, mts = feed_meta(split)
    (tmp / split).mkdir(parents=True)
    files = sorted((FEATS / split).glob("*.parquet"))
    for f in files:
        t = pq.read_table(f, columns=["feed_id", "item_id", "user_id"])
        feed = t.column("feed_id").to_numpy().astype(np.int64)
        item = t.column("item_id").to_numpy().astype(np.int64)
        user = t.column("user_id").to_numpy().astype(np.int64)
        if split == "train":
            j = np.searchsorted(mf, feed)
            assert (mf[j] == feed).all()
            d = np.clip((mts[j] + 3 * 3600) // 86400 - 20702, 0, len(train_tbl) - 1)
            tbl = train_tbl[d, parity(user)]
            self_ = np.zeros(len(feed), np.float32)
        else:
            tbl = np.full(len(feed), val_tbl if split == "val" else test_tbl)
            inref = np.ones(len(feed), bool) if split == "val" else np.isin(feed, test_ref)
            self_ = (inref & (user != 0)).astype(np.float32)
        ch = np.zeros(len(item), np.float32)
        cc = np.zeros(len(item), np.float32)
        for k in np.unique(tbl):
            m = tbl == k
            keys, tch, tcc = TB[int(k)]
            j = np.minimum(np.searchsorted(keys, item[m]), len(keys) - 1)
            hit = keys[j] == item[m]
            ch[m] = np.where(hit, tch[j], 0)
            cc[m] = np.where(hit, tcc[j], 0)
        cc = np.maximum(cc - self_, 0)
        cols = {"feed_id": t.column("feed_id"), "item_id": t.column("item_id")}
        for nm, v in [("cp_ch", np.log1p(ch)), ("cp_cc", np.log1p(cc))]:
            rk, zz = NF.in_feed(feed, v.astype(np.float64))
            cols[nm], cols[nm + "_rk"], cols[nm + "_z"] = pa.array(v.astype(np.float32)), pa.array(rk), pa.array(zz)
        pq.write_table(pa.table(cols), tmp / split / f.name)
    print(f"{split}: файлов {len(files)}; последний файл: ch>0 {float((ch > 0).mean()):.3f}, cc>0 {float((cc > 0).mean()):.3f}", flush=True)
if OUT.exists():
    shutil.rmtree(OUT)
os.replace(tmp, OUT)
print(f"готово: {OUT}")
