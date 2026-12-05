"""19.11 (H05): признаки канала будущего для стека LGB — те же, что видит сеть (nn_rank.py, Block.make, блок lead), из feats\\lead_rnd.

Окно будущего ленты h (часы), квантуется вниз до LEAD_W = 2/6/24/48/96 ч:
  train — случайное U(0, 96) ∧ доступное (как при обучении сетей; стек учится доверять каналу в зависимости от окна);
  val   — до конца своего дня (аналог 29.09, как у сетей при оценке);
  test  — всё доступное до конца 29.09 (≤ 96 ч − ε).
Колонки: ld_has, ld_logn, ld_d51, ld_logdt1, ld_d5l, ld_logw, ld_d5l_z (z-score d5l в ленте). Строки — кандидаты файла по порядку
(как в feats\\<split>); train — только файлы, которые есть в feats\\train (32 OOF-файла).
  python3.10 27_lead_stack.py  ->  D:\\avitoTech\\feats\\lead_stk\\{train,val,test}\\<файл>.parquet
"""
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from common import parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
FEATS = Path(r"D:\avitoTech\feats")
LEAD = FEATS / "lead_rnd"
OUT = FEATS / "lead_stk"
W = np.array([2.0, 6.0, 24.0, 48.0, 96.0], np.float32)
HMAX = 96.0


def avail(ts, split):
    d = (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702
    if split == "train":
        end_day = np.where(d <= 8, 8, 13)
    elif split == "val":
        end_day = d
    else:
        end_day = np.full_like(d, 23)
    end = (end_day + 20702 + 1) * 86400 - 3 * 3600
    return np.clip((end - ts.astype(np.int64)) / 3600.0, 0.0, 1e4).astype(np.float32)


def one(split, f, seed):
    out = OUT / split / Path(f).name
    if out.exists():
        return
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id"])
    it = t.column("item_id").combine_chunks()
    n = np.diff(it.offsets.to_numpy())
    nr = int(n.sum())
    z = np.load(LEAD / split / (Path(f).name + ".npz"))
    assert int(z["nrows"][0]) == nr, (f, int(z["nrows"][0]), nr)
    li = z["idx"]
    dt1 = np.full(nr, np.inf, np.float32); dt1[li] = z["dt1"]
    d51 = np.zeros(nr, np.float32); d51[li] = np.nan_to_num(z["d51"])
    ln_ = np.zeros((nr, len(W)), np.float32); ln_[li] = z["n"]
    d5l = np.zeros((nr, len(W)), np.float32); d5l[li] = np.nan_to_num(z["d5l"])
    av = avail(t.column("timestamp").to_numpy(), split)
    if split == "train":
        h = np.minimum(np.random.default_rng(seed).uniform(0.0, HMAX, len(av)), av)
    else:
        h = np.minimum(av, HMAX - 1e-3)
    jr = np.repeat(np.searchsorted(W, h, side="right") - 1, n)
    ok = jr >= 0
    jc = np.maximum(jr, 0)
    rows = np.arange(nr)
    n_ = np.where(ok, ln_[rows, jc], 0.0)
    has = n_ > 0
    c = {"ld_has": has.astype(np.float32), "ld_logn": np.log1p(n_).astype(np.float32),
         "ld_d51": np.where(has, 10.0 * d51, 0.0).astype(np.float32),
         "ld_logdt1": np.where(has, np.log1p(np.minimum(dt1, 1e4)), 0.0).astype(np.float32),
         "ld_d5l": np.where(has, 10.0 * d5l[rows, jc], 0.0).astype(np.float32),
         "ld_logw": (np.where(ok, np.log1p(W[jc]), 0.0) / 5.0).astype(np.float32)}
    g = np.repeat(np.arange(len(n)), n)
    x = c["ld_d5l"].astype(np.float64)
    m = np.bincount(g, x) / np.maximum(n, 1)
    v = np.bincount(g, (x - m[g]) ** 2) / np.maximum(n, 1)
    c["ld_d5l_z"] = ((x - m[g]) / (np.sqrt(v[g]) + 1e-6)).astype(np.float32)
    tab = pa.table({"feed_id": pa.array(np.repeat(t.column("feed_id").to_numpy(), n).astype(np.int32)),
                    "item_id": pa.array(it.flatten().to_numpy().astype(np.int32)), **{k: pa.array(v_) for k, v_ in c.items()}})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(tab, tmp)
    os.replace(tmp, out)
    return float(has.mean())


if __name__ == "__main__":
    names = {p.name for p in (FEATS / "train").glob("*.parquet")}
    for split in ("train", "val", "test"):
        fs = [f for f in parts(DATA, split) if split != "train" or Path(f).name in names]
        hs = []
        for i, f in enumerate(fs):
            r = one(split, f, 7919 + i)
            if r is not None:
                hs.append(r)
        print(f"{split}: файлов {len(fs)}, доля кандидатов с будущим показом в окне {np.mean(hs) if hs else float('nan'):.3f}", flush=True)
    (OUT / "DONE").write_text("ok")
